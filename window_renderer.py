"""
window_renderer.py — Perspective warp + minimalist corner UI.

Warps effect textures into the hand-defined quadrilateral and draws
corner dots with connecting lines.
"""

import cv2
import numpy as np
import math


def compute_window_corners(left_point, right_point, frame_shape):
    """
    Compute 4 corners of the window from two pinch points (one per hand).

    The two pinch points define the horizontal span. The vertical span is
    derived proportionally (roughly 9:16 aspect ratio inverted, giving a
    landscape window).

    Args:
        left_point: (x, y) from the left-side hand.
        right_point: (x, y) from the right-side hand.
        frame_shape: (height, width, channels) of the frame.

    Returns:
        np.array of 4 corners: [top_left, top_right, bottom_right, bottom_left]
    """
    h, w = frame_shape[:2]

    lx, ly = left_point
    rx, ry = right_point

    # Ensure left is actually left
    if lx > rx:
        lx, ly, rx, ry = rx, ry, lx, ly

    # Calculate horizontal distance and derive vertical extent
    dx = rx - lx
    dy = ry - ly

    # Window height is ~50% of width for a landscape feel
    half_h = max(int(dx * 0.28), 30)

    # Center line between the two points
    mid_y = (ly + ry) / 2

    # Four corners with slight perspective from hand positions
    top_left = [lx, int(mid_y - half_h + (ly - mid_y) * 0.3)]
    top_right = [rx, int(mid_y - half_h + (ry - mid_y) * 0.3)]
    bottom_right = [rx, int(mid_y + half_h + (ry - mid_y) * 0.3)]
    bottom_left = [lx, int(mid_y + half_h + (ly - mid_y) * 0.3)]

    # Clamp to frame bounds
    for pt in [top_left, top_right, bottom_right, bottom_left]:
        pt[0] = max(0, min(pt[0], w - 1))
        pt[1] = max(0, min(pt[1], h - 1))

    return np.array([top_left, top_right, bottom_right, bottom_left], dtype=np.float32)


def warp_effect_into_window(frame, effect_frame, corners):
    """
    Warp the effect frame into the quadrilateral defined by corners and
    composite it onto the camera frame.

    Args:
        frame: The camera frame (BGR, will be modified in-place).
        effect_frame: The effect texture (BGR).
        corners: np.array of 4 corner points [TL, TR, BR, BL].

    Returns:
        The composited frame.
    """
    eh, ew = effect_frame.shape[:2]
    if eh <= 0 or ew <= 0:
        return frame

    h, w = frame.shape[:2]

    # Source corners (effect image)
    src_pts = np.array([[0, 0], [ew, 0], [ew, eh], [0, eh]], dtype=np.float32)

    # Destination corners (hand-defined quad)
    dst_pts = corners.astype(np.float32)

    # Compute perspective transform
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)

    # Warp the effect
    warped = cv2.warpPerspective(effect_frame, M, (w, h))

    # Create mask for the warped region
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, dst_pts.astype(np.int32), 255)

    # Slight feathering at edges for smoother blending
    mask_blurred = cv2.GaussianBlur(mask, (5, 5), 0)
    mask_3ch = cv2.merge([mask_blurred, mask_blurred, mask_blurred]).astype(np.float32) / 255.0

    # Composite
    result = frame.astype(np.float32) * (1 - mask_3ch) + warped.astype(np.float32) * mask_3ch
    return result.astype(np.uint8)


def extract_window_region(frame, corners):
    """
    Extract the rectangular region of the camera frame that corresponds
    to the window area (for effects that process camera input).

    Args:
        frame: The camera frame.
        corners: np.array of 4 corner points [TL, TR, BR, BL].

    Returns:
        Cropped and perspective-corrected rectangular region.
    """
    # Compute bounding rectangle dimensions
    tl, tr, br, bl = corners
    width = int(max(
        np.linalg.norm(tr - tl),
        np.linalg.norm(br - bl)
    ))
    height = int(max(
        np.linalg.norm(bl - tl),
        np.linalg.norm(br - tr)
    ))

    width = max(width, 1)
    height = max(height, 1)

    dst_pts = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(corners.astype(np.float32), dst_pts)
    cropped = cv2.warpPerspective(frame, M, (width, height))

    return cropped


def draw_corner_ui(frame, corners, accent_color, time):
    """
    Draw minimalist corner UI — small dots at corners with thin connecting lines.

    Args:
        frame: Frame to draw on (modified in-place).
        corners: np.array of 4 corner points.
        accent_color: BGR color tuple.
        time: Current time for animation.
    """
    pts = corners.astype(np.int32)

    # Pulsing dot size
    pulse = math.sin(time * 4) * 0.3 + 1.0  # 0.7 to 1.3
    dot_radius = int(5 * pulse)

    # Draw connecting lines (thin, slightly transparent via overlay)
    overlay = frame.copy()
    for i in range(4):
        pt1 = tuple(pts[i])
        pt2 = tuple(pts[(i + 1) % 4])
        cv2.line(overlay, pt1, pt2, accent_color, 1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Draw corner dots
    for pt in pts:
        # Outer glow
        cv2.circle(frame, tuple(pt), dot_radius + 3, accent_color, 1, cv2.LINE_AA)
        # Inner filled dot
        cv2.circle(frame, tuple(pt), dot_radius, accent_color, -1, cv2.LINE_AA)
        # Bright center
        cv2.circle(frame, tuple(pt), max(dot_radius - 2, 1), (255, 255, 255), -1, cv2.LINE_AA)


def draw_effect_label(frame, effect_name, accent_color):
    """Draw the current effect name in the bottom-left corner."""
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 1

    text = f"// {effect_name}"
    text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
    x = 15
    y = h - 20

    # Background pill
    cv2.rectangle(
        frame,
        (x - 8, y - text_size[1] - 8),
        (x + text_size[0] + 8, y + 8),
        (0, 0, 0),
        -1,
    )
    cv2.rectangle(
        frame,
        (x - 8, y - text_size[1] - 8),
        (x + text_size[0] + 8, y + 8),
        accent_color,
        1,
    )

    # Text
    cv2.putText(frame, text, (x, y), font, font_scale, accent_color, thickness, cv2.LINE_AA)
