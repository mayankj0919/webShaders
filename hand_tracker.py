"""
hand_tracker.py — MediaPipe hand detection + pinch gesture classification.

Uses MediaPipe Tasks API (v1.0+) with LIVE_STREAM mode for real-time
hand landmark detection. Classifies pinch type (index/middle/ring) and
returns individual fingertip positions for window corners.

Behavior:
  - Pinch both hands with the same finger to ACTIVATE an effect
  - Once active, the window follows the 4 fingertips (thumb + active finger per hand)
  - Effect persists after releasing the pinch (follows fingertips)
  - Pinch a DIFFERENT finger pair to SWITCH effects
  - Window disappears only when hands are lost
"""

import math
import threading
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Landmark indices for fingertips
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_TIP = 12
RING_TIP = 16

# Pinch types
PINCH_NONE = "none"
PINCH_INDEX = "index"
PINCH_MIDDLE = "middle"
PINCH_RING = "ring"

# Map pinch type to the fingertip landmark index
PINCH_TO_TIP = {
    PINCH_INDEX: INDEX_TIP,
    PINCH_MIDDLE: MIDDLE_TIP,
    PINCH_RING: RING_TIP,
}

# Distance threshold (normalized coords) to consider a pinch active
PINCH_THRESHOLD = 0.06

# Smoothing factor for exponential moving average (0 = full smooth, 1 = no smooth)
SMOOTH_ALPHA = 0.35

# Path to the .task model file
MODEL_PATH = "hand_landmarker.task"


def _smooth_point(new_pt, prev_pt, alpha=SMOOTH_ALPHA):
    """Apply exponential moving average smoothing to a point."""
    if prev_pt is None:
        return new_pt
    sx = int(alpha * new_pt[0] + (1 - alpha) * prev_pt[0])
    sy = int(alpha * new_pt[1] + (1 - alpha) * prev_pt[1])
    return (sx, sy)


class HandTracker:
    """
    Tracks two hands and detects pinch gestures.

    Returns 4 fingertip positions (thumb + active finger per hand) that
    define the window corners. Remembers the active effect after pinch release.
    """

    def __init__(self):
        self._latest_result = None
        self._result_lock = threading.Lock()

        # Currently active effect (persists after pinch release)
        self._active_effect = PINCH_NONE

        # Smoothed fingertip positions: {key: (x, y)}
        # Keys: "left_thumb", "left_finger", "right_thumb", "right_finger"
        self._smooth = {}

        # Configure HandLandmarker with LIVE_STREAM mode
        base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.LIVE_STREAM,
            num_hands=2,
            min_hand_detection_confidence=0.7,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6,
            result_callback=self._result_callback,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._timestamp_ms = 0

    def _result_callback(self, result, output_image, timestamp_ms):
        """Callback for LIVE_STREAM async results."""
        with self._result_lock:
            self._latest_result = result

    def detect_async(self, frame_rgb):
        """
        Send a frame for async detection. Call this every frame.

        Args:
            frame_rgb: RGB numpy array from the webcam.
        """
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        self._landmarker.detect_async(mp_image, self._timestamp_ms)
        self._timestamp_ms += 33  # ~30fps timestamps

    def _detect_pinch(self, landmarks_list):
        """Detect which finger (if any) is pinching the thumb."""
        thumb = landmarks_list[THUMB_TIP]
        best_pinch = PINCH_NONE
        best_dist = float("inf")

        for pinch_type, tip_idx in PINCH_TO_TIP.items():
            tip = landmarks_list[tip_idx]
            dist = math.sqrt(
                (thumb.x - tip.x) ** 2
                + (thumb.y - tip.y) ** 2
                + (thumb.z - tip.z) ** 2
            )
            if dist < PINCH_THRESHOLD and dist < best_dist:
                best_pinch = pinch_type
                best_dist = dist

        return best_pinch

    def _landmark_to_pixel(self, landmark, w, h):
        """Convert a normalized landmark to pixel coordinates."""
        return (int(landmark.x * w), int(landmark.y * h))

    def get_results(self, frame_shape):
        """
        Process the latest detection results and return tracking data.

        Args:
            frame_shape: (height, width, channels) of the frame.

        Returns:
            dict with keys:
                "active_effect": PINCH_* constant — the currently active effect
                "corners": list of 4 (x,y) tuples [left_thumb, left_finger,
                           right_finger, right_thumb] or None if no hands detected
                "hands_detected": number of hands detected (0, 1, or 2)
        """
        h, w = frame_shape[:2]

        with self._result_lock:
            result = self._latest_result

        # Parse per-hand data
        hands = {}  # label -> landmarks_list
        pinches = {}  # label -> PINCH_* type

        if result and result.hand_landmarks and result.handedness:
            for landmarks_list, handedness_list in zip(
                result.hand_landmarks, result.handedness
            ):
                label = handedness_list[0].category_name  # "Left" or "Right"
                hands[label] = landmarks_list
                pinches[label] = self._detect_pinch(landmarks_list)

        hands_detected = len(hands)

        # If no hands, deactivate
        if hands_detected == 0:
            self._active_effect = PINCH_NONE
            self._smooth.clear()
            return {
                "active_effect": PINCH_NONE,
                "corners": None,
                "hands_detected": 0,
            }

        # Check if both hands are pinching the same finger → activate/switch
        if (
            "Left" in pinches
            and "Right" in pinches
            and pinches["Left"] != PINCH_NONE
            and pinches["Left"] == pinches["Right"]
        ):
            self._active_effect = pinches["Left"]

        # If we have an active effect and both hands are visible, track fingertips
        if self._active_effect != PINCH_NONE and "Left" in hands and "Right" in hands:
            finger_tip_idx = PINCH_TO_TIP[self._active_effect]

            # Get raw fingertip positions
            left_lm = hands["Left"]
            right_lm = hands["Right"]

            raw_lt = self._landmark_to_pixel(left_lm[THUMB_TIP], w, h)
            raw_lf = self._landmark_to_pixel(left_lm[finger_tip_idx], w, h)
            raw_rt = self._landmark_to_pixel(right_lm[THUMB_TIP], w, h)
            raw_rf = self._landmark_to_pixel(right_lm[finger_tip_idx], w, h)

            # Smooth all 4 points
            lt = _smooth_point(raw_lt, self._smooth.get("left_thumb"))
            lf = _smooth_point(raw_lf, self._smooth.get("left_finger"))
            rt = _smooth_point(raw_rt, self._smooth.get("right_thumb"))
            rf = _smooth_point(raw_rf, self._smooth.get("right_finger"))

            self._smooth["left_thumb"] = lt
            self._smooth["left_finger"] = lf
            self._smooth["right_thumb"] = rt
            self._smooth["right_finger"] = rf

            # Arrange as corners:
            # The finger tips are typically above the thumbs, so:
            #   left_finger = top-left,  right_finger = top-right
            #   left_thumb  = bottom-left, right_thumb = bottom-right
            corners = [lf, rf, rt, lt]  # TL, TR, BR, BL

            return {
                "active_effect": self._active_effect,
                "corners": corners,
                "hands_detected": hands_detected,
            }

        # Active effect but only one hand visible — keep effect, no window
        return {
            "active_effect": self._active_effect,
            "corners": None,
            "hands_detected": hands_detected,
        }

    def release(self):
        """Release MediaPipe resources."""
        self._landmarker.close()
