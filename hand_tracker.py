"""
hand_tracker.py — MediaPipe hand detection + pinch gesture classification.

Uses MediaPipe Tasks API (v1.0+) with LIVE_STREAM mode for real-time
hand landmark detection. Classifies pinch type (index/middle/ring) and
returns smoothed pinch midpoint coordinates for window rendering.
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

# Distance threshold (normalized coords) to consider a pinch active
PINCH_THRESHOLD = 0.06

# Smoothing factor for exponential moving average (0 = full smooth, 1 = no smooth)
SMOOTH_ALPHA = 0.35

# Path to the .task model file
MODEL_PATH = "hand_landmarker.task"


class HandTracker:
    """Tracks two hands and detects pinch gestures with smoothed positions."""

    def __init__(self):
        self._latest_result = None
        self._result_lock = threading.Lock()

        # Smoothed pinch points per hand: {"Left": (x, y), "Right": (x, y)}
        self._smooth_points = {"Left": None, "Right": None}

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

    def get_results(self, frame_shape):
        """
        Process the latest detection results and return pinch data.

        Args:
            frame_shape: (height, width, channels) of the frame.

        Returns:
            dict with keys:
                "left_pinch": PINCH_* constant
                "right_pinch": PINCH_* constant
                "left_point": (x, y) pixel coords or None
                "right_point": (x, y) pixel coords or None
                "pinch_type": the agreed-upon pinch type if both hands match, else PINCH_NONE
        """
        h, w = frame_shape[:2]

        with self._result_lock:
            result = self._latest_result

        hand_data = {
            "Left": {"pinch": PINCH_NONE, "point": None},
            "Right": {"pinch": PINCH_NONE, "point": None},
        }

        if result and result.hand_landmarks and result.handedness:
            for landmarks_list, handedness_list in zip(
                result.hand_landmarks, result.handedness
            ):
                # handedness_list[0].category_name is "Left" or "Right"
                label = handedness_list[0].category_name

                thumb = landmarks_list[THUMB_TIP]

                # Calculate distances to each fingertip
                fingers = {
                    PINCH_INDEX: landmarks_list[INDEX_TIP],
                    PINCH_MIDDLE: landmarks_list[MIDDLE_TIP],
                    PINCH_RING: landmarks_list[RING_TIP],
                }

                best_pinch = PINCH_NONE
                best_dist = float("inf")
                best_mid = None

                for pinch_type, tip in fingers.items():
                    dist = math.sqrt(
                        (thumb.x - tip.x) ** 2
                        + (thumb.y - tip.y) ** 2
                        + (thumb.z - tip.z) ** 2
                    )
                    if dist < PINCH_THRESHOLD and dist < best_dist:
                        best_pinch = pinch_type
                        best_dist = dist
                        # Midpoint between thumb and finger tip in pixel coords
                        best_mid = (
                            int((thumb.x + tip.x) / 2 * w),
                            int((thumb.y + tip.y) / 2 * h),
                        )

                # Apply smoothing
                if best_mid is not None:
                    prev = self._smooth_points.get(label)
                    if prev is not None:
                        sx = int(
                            SMOOTH_ALPHA * best_mid[0]
                            + (1 - SMOOTH_ALPHA) * prev[0]
                        )
                        sy = int(
                            SMOOTH_ALPHA * best_mid[1]
                            + (1 - SMOOTH_ALPHA) * prev[1]
                        )
                        best_mid = (sx, sy)
                    self._smooth_points[label] = best_mid
                else:
                    self._smooth_points[label] = None

                hand_data[label] = {"pinch": best_pinch, "point": best_mid}

        # Determine agreed pinch type (both hands must match)
        left = hand_data["Left"]
        right = hand_data["Right"]

        if (
            left["pinch"] != PINCH_NONE
            and left["pinch"] == right["pinch"]
            and left["point"] is not None
            and right["point"] is not None
        ):
            pinch_type = left["pinch"]
        else:
            pinch_type = PINCH_NONE

        return {
            "left_pinch": left["pinch"],
            "right_pinch": right["pinch"],
            "left_point": left["point"],
            "right_point": right["point"],
            "pinch_type": pinch_type,
        }

    def release(self):
        """Release MediaPipe resources."""
        self._landmarker.close()
