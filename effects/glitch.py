"""
glitch.py — Digital Glitch effect.

Processes the webcam region with RGB channel splitting, scanlines,
block displacement, color inversion flashes, and CRT-style distortion.
"""

import numpy as np
import cv2
from .base import Effect


class GlitchEffect(Effect):
    """CRT/VHS-style digital glitch on the webcam feed."""

    def __init__(self):
        # Accent: neon green
        super().__init__("DIGITAL GLITCH", (80, 255, 80))
        self._next_glitch_time = 0
        self._glitch_active = False
        self._glitch_intensity = 0

    def generate(self, width: int, height: int, time: float, frame: np.ndarray = None) -> np.ndarray:
        if width <= 0 or height <= 0:
            return np.zeros((max(height, 1), max(width, 1), 3), dtype=np.uint8)

        # If no webcam frame provided, generate a dark grid pattern
        if frame is None:
            img = np.zeros((height, width, 3), dtype=np.uint8)
            # Grid pattern
            for y in range(0, height, 20):
                cv2.line(img, (0, y), (width, y), (0, 40, 0), 1)
            for x in range(0, width, 20):
                cv2.line(img, (x, 0), (x, height), (0, 40, 0), 1)
        else:
            img = cv2.resize(frame, (width, height))

        # Determine glitch intensity (random bursts)
        if time > self._next_glitch_time:
            self._glitch_active = np.random.random() > 0.3
            self._glitch_intensity = np.random.random() * 0.8 + 0.2 if self._glitch_active else 0
            self._next_glitch_time = time + np.random.random() * 0.3 + 0.05

        result = img.copy()

        # --- RGB Channel Offset ---
        if self._glitch_intensity > 0.2:
            shift = int(self._glitch_intensity * 12) + 2
            b, g, r = cv2.split(result)
            # Shift red channel right, blue channel left
            r = np.roll(r, shift, axis=1)
            b = np.roll(b, -shift, axis=1)
            # Slight vertical shift on green
            g = np.roll(g, int(shift * 0.5), axis=0)
            result = cv2.merge([b, g, r])

        # --- Scanlines ---
        scanline_overlay = np.zeros_like(result)
        scanline_spacing = 3
        for y in range(0, height, scanline_spacing):
            scanline_overlay[y, :] = (20, 20, 20)
        # Animated scanline crawl
        crawl_offset = int(time * 60) % scanline_spacing
        scanline_overlay = np.roll(scanline_overlay, crawl_offset, axis=0)
        result = cv2.subtract(result, scanline_overlay)

        # --- Block Displacement ---
        if self._glitch_intensity > 0.4:
            num_blocks = int(self._glitch_intensity * 6)
            for _ in range(num_blocks):
                block_h = np.random.randint(5, max(height // 8, 6))
                block_y = np.random.randint(0, max(height - block_h, 1))
                shift_x = np.random.randint(-int(width * 0.15), int(width * 0.15))
                block = result[block_y:block_y + block_h, :].copy()
                block = np.roll(block, shift_x, axis=1)
                result[block_y:block_y + block_h, :] = block

        # --- Color Inversion Flash ---
        if self._glitch_intensity > 0.7 and np.random.random() > 0.7:
            # Invert a random horizontal strip
            strip_h = np.random.randint(height // 6, height // 3)
            strip_y = np.random.randint(0, max(height - strip_h, 1))
            result[strip_y:strip_y + strip_h] = 255 - result[strip_y:strip_y + strip_h]

        # --- Noise Grain ---
        noise_intensity = self._glitch_intensity * 30
        if noise_intensity > 5:
            noise = np.random.randint(
                -int(noise_intensity), int(noise_intensity) + 1,
                result.shape, dtype=np.int16
            )
            result = np.clip(result.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # --- Subtle green tint ---
        tint = np.zeros_like(result)
        tint[:, :, 1] = 15  # Green channel boost
        result = cv2.add(result, tint)

        # --- CRT vignette ---
        Y, X = np.ogrid[:height, :width]
        cx, cy = width / 2, height / 2
        dist = np.sqrt(((X - cx) / (width / 2)) ** 2 + ((Y - cy) / (height / 2)) ** 2)
        vignette = np.clip(1.0 - (dist - 0.6) * 1.5, 0.3, 1.0)
        vignette = np.stack([vignette] * 3, axis=-1).astype(np.float32)
        result = (result.astype(np.float32) * vignette).astype(np.uint8)

        return result
