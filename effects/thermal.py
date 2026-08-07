"""
thermal.py — Thermal Scanner effect.

Applies an infrared/thermal vision colormap to the webcam feed with
edge-glow heat signatures and animated scan line.
"""

import numpy as np
import cv2
from .base import Effect


class ThermalEffect(Effect):
    """Thermal/infrared vision with edge glow and sweep line."""

    def __init__(self):
        # Accent: hot orange-red
        super().__init__("THERMAL SCAN", (40, 100, 255))

    def generate(self, width: int, height: int, time: float, frame: np.ndarray = None) -> np.ndarray:
        if width <= 0 or height <= 0:
            return np.zeros((max(height, 1), max(width, 1), 3), dtype=np.uint8)

        if frame is None:
            # Generate a synthetic heat pattern if no camera frame
            Y, X = np.ogrid[:height, :width]
            cx, cy = width / 2, height / 2
            dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
            gray = (np.sin(dist * 0.05 - time * 2) * 127 + 128).astype(np.uint8)
        else:
            img = cv2.resize(frame, (width, height))
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Apply thermal colormap (INFERNO gives excellent thermal look)
        thermal = cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)

        # --- Edge Glow (heat signatures) ---
        # Use adaptive threshold edges for cleaner results
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 120)

        # Dilate edges slightly for glow base
        kernel = np.ones((2, 2), np.uint8)
        edges_dilated = cv2.dilate(edges, kernel, iterations=1)

        # Create colored edge overlay (bright white-yellow for hot edges)
        edge_color = np.zeros_like(thermal)
        edge_color[edges_dilated > 0] = (180, 230, 255)  # Warm white-yellow

        # Blur the edge overlay for glow effect
        edge_glow = cv2.GaussianBlur(edge_color, (7, 7), 0)
        thermal = cv2.addWeighted(thermal, 0.85, edge_glow, 0.4, 0)

        # --- Animated Scan Line ---
        scan_y = int((time * 80) % height)
        scan_thickness = 3
        for dy in range(-scan_thickness, scan_thickness + 1):
            y = (scan_y + dy) % height
            alpha = 1.0 - abs(dy) / (scan_thickness + 1)
            scan_color = np.array([180, 255, 255], dtype=np.float32) * alpha
            thermal[y, :] = np.clip(
                thermal[y, :].astype(np.float32) + scan_color, 0, 255
            ).astype(np.uint8)

        # --- Temperature Overlay Grid ---
        # Subtle grid lines for "scanner" feel
        grid_spacing = 30
        grid_color = (60, 60, 80)
        for gy in range(0, height, grid_spacing):
            cv2.line(thermal, (0, gy), (width, gy), grid_color, 1, cv2.LINE_AA)
        for gx in range(0, width, grid_spacing):
            cv2.line(thermal, (gx, 0), (gx, height), grid_color, 1, cv2.LINE_AA)

        # --- Vignette ---
        Y, X = np.ogrid[:height, :width]
        cx, cy = width / 2, height / 2
        dist = np.sqrt(((X - cx) / max(width / 2, 1)) ** 2 + ((Y - cy) / max(height / 2, 1)) ** 2)
        vignette = np.clip(1.0 - (dist - 0.7) * 1.2, 0.2, 1.0)
        vignette = np.stack([vignette] * 3, axis=-1).astype(np.float32)
        thermal = (thermal.astype(np.float32) * vignette).astype(np.uint8)

        return thermal
