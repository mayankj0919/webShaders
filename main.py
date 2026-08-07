"""
main.py — Entry point for the hand-tracked visual shader window.

Uses MediaPipe to detect hand pinch gestures and renders different
procedural effects inside a perspective-corrected window between the hands.

Controls:
    Q / ESC  → Quit
    F        → Toggle fullscreen
"""

import sys
import time
import cv2
import numpy as np

from hand_tracker import HandTracker, PINCH_NONE
from effects import create_effects
from window_renderer import (
    compute_window_corners,
    warp_effect_into_window,
    extract_window_region,
    draw_corner_ui,
    draw_effect_label,
)


WINDOW_NAME = "webShaders"


def main():
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam. Check your camera connection.")
        sys.exit(1)

    # Try to set higher resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # Initialize components
    tracker = HandTracker()
    effects = create_effects()

    # Window setup
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1280, 720)
    fullscreen = False

    start_time = time.time()
    prev_time = start_time
    fps_smooth = 30.0

    print("=" * 50)
    print("  webShaders — Hand-Tracked Visual Effects")
    print("=" * 50)
    print()
    print("  Pinch gestures (both hands):")
    print("    Thumb + Index  → Plasma Nebula")
    print("    Thumb + Middle → Digital Glitch")
    print("    Thumb + Ring   → Thermal Scan")
    print()
    print("  Controls:")
    print("    Q / ESC → Quit")
    print("    F       → Toggle fullscreen")
    print("=" * 50)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to read from webcam.")
            break

        # Mirror the frame
        frame = cv2.flip(frame, 1)
        current_time = time.time()
        elapsed = current_time - start_time

        # FPS calculation
        dt = current_time - prev_time
        if dt > 0:
            fps_smooth = 0.9 * fps_smooth + 0.1 * (1.0 / dt)
        prev_time = current_time

        # Convert to RGB for MediaPipe
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # Send frame for async detection
        frame_rgb_copy = frame_rgb.copy()
        tracker.detect_async(frame_rgb_copy)
        # Get latest results
        hand_data = tracker.get_results(frame.shape)

        pinch_type = hand_data["pinch_type"]

        if pinch_type != PINCH_NONE and hand_data["left_point"] and hand_data["right_point"]:
            effect = effects[pinch_type]

            # Compute window corners from hand positions
            corners = compute_window_corners(
                hand_data["left_point"],
                hand_data["right_point"],
                frame.shape,
            )

            # Calculate effect dimensions from corners
            tl, tr, br, bl = corners
            eff_w = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
            eff_h = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
            eff_w = max(eff_w, 4)
            eff_h = max(eff_h, 4)

            # For effects that use the camera feed, extract the region
            cam_region = extract_window_region(frame, corners)

            # Generate the effect
            effect_frame = effect.generate(eff_w, eff_h, elapsed, frame=cam_region)

            # Warp effect into the window and composite
            frame = warp_effect_into_window(frame, effect_frame, corners)

            # Draw corner UI
            draw_corner_ui(frame, corners, effect.accent_color, elapsed)

            # Draw effect label
            draw_effect_label(frame, effect.name, effect.accent_color)

        # Draw FPS counter (top-right)
        fps_text = f"{int(fps_smooth)} FPS"
        h, w = frame.shape[:2]
        cv2.putText(
            frame, fps_text,
            (w - 100, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
            (100, 100, 100), 1, cv2.LINE_AA,
        )

        # Display
        cv2.imshow(WINDOW_NAME, frame)

        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:  # Q or ESC
            break
        elif key == ord("f"):
            fullscreen = not fullscreen
            if fullscreen:
                cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            else:
                cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)

    # Cleanup
    tracker.release()
    cap.release()
    cv2.destroyAllWindows()
    print("\n[INFO] webShaders closed.")


if __name__ == "__main__":
    main()
