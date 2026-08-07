"""
plasma.py — Plasma Nebula effect.

Animated procedural plasma using layered sine waves with vibrant cosmic colors.
Adds particle-like bright spots for a nebula feel.
"""

import numpy as np
import cv2
from .base import Effect


class PlasmaEffect(Effect):
    """Swirling cosmic plasma with pulsing bright nodes."""

    def __init__(self):
        # Accent: electric cyan-purple
        super().__init__("PLASMA NEBULA", (255, 180, 50))
        self._particles = None
        self._particle_count = 40

    def _init_particles(self, width, height):
        """Initialize random particle positions and properties."""
        self._particles = {
            "x": np.random.rand(self._particle_count) * width,
            "y": np.random.rand(self._particle_count) * height,
            "speed": np.random.rand(self._particle_count) * 0.5 + 0.2,
            "size": np.random.randint(1, 4, self._particle_count),
            "phase": np.random.rand(self._particle_count) * np.pi * 2,
        }

    def generate(self, width: int, height: int, time: float, frame: np.ndarray = None) -> np.ndarray:
        if width <= 0 or height <= 0:
            return np.zeros((max(height, 1), max(width, 1), 3), dtype=np.uint8)

        # Create coordinate grids (downscaled for performance)
        scale = 2
        sw, sh = max(width // scale, 1), max(height // scale, 1)
        x = np.linspace(0, 4 * np.pi, sw)
        y = np.linspace(0, 4 * np.pi, sh)
        X, Y = np.meshgrid(x, y)

        t = time * 0.8

        # Layered plasma function
        v1 = np.sin(X * 1.0 + t)
        v2 = np.sin(Y * 1.2 - t * 0.7)
        v3 = np.sin((X + Y) * 0.7 + t * 0.5)
        v4 = np.sin(np.sqrt(X ** 2 + Y ** 2 + 1) * 0.8 - t * 0.6)
        v5 = np.sin(X * 0.5 + np.sin(Y * 0.5 + t * 0.3) * 2)

        v = (v1 + v2 + v3 + v4 + v5) / 5.0  # Range [-1, 1]

        # Map to hue (purple-blue-cyan-pink range: ~120-300 in OpenCV's 0-180 scale)
        hue = ((v + 1) / 2 * 80 + 100).astype(np.uint8)  # 100-180 range
        sat = np.full_like(hue, 220, dtype=np.uint8)
        val_base = ((v + 1) / 2 * 180 + 60).astype(np.uint8)

        # Add pulsing brightness
        pulse = (np.sin(time * 2.5) + 1) / 2 * 30
        val = np.clip(val_base.astype(np.float32) + pulse, 0, 255).astype(np.uint8)

        hsv = np.stack([hue, sat, val], axis=-1)
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        # Upscale back to target size
        if scale > 1:
            bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_LINEAR)

        # Add bright particle nodes
        if self._particles is None or abs(self._particles["x"].max() - width) > width * 0.3:
            self._init_particles(width, height)

        overlay = bgr.copy()
        for i in range(self._particle_count):
            px = int(self._particles["x"][i]) % width
            py = int(self._particles["y"][i]) % height
            brightness = (np.sin(time * self._particles["speed"][i] * 3 + self._particles["phase"][i]) + 1) / 2
            if brightness > 0.6:
                size = int(self._particles["size"][i] * brightness * 3)
                color = (
                    int(200 + 55 * brightness),
                    int(180 + 75 * brightness),
                    int(255 * brightness),
                )
                cv2.circle(overlay, (px, py), max(size, 1), color, -1)

            # Drift particles slowly
            self._particles["x"][i] += np.sin(time * 0.3 + self._particles["phase"][i]) * 0.5
            self._particles["y"][i] += np.cos(time * 0.2 + self._particles["phase"][i]) * 0.3

        # Blend particles with glow
        bgr = cv2.addWeighted(bgr, 0.7, overlay, 0.3, 0)

        # Soft glow pass
        glow = cv2.GaussianBlur(bgr, (0, 0), sigmaX=3)
        bgr = cv2.addWeighted(bgr, 0.8, glow, 0.2, 0)

        return bgr
