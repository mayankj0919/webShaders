"""
base.py — Abstract base class for all visual effects.

Effects are thin wrappers that delegate rendering to the ShaderEngine.
"""

from abc import ABC, abstractmethod
import numpy as np
import cv2


class Effect(ABC):
    """Base class for visual effects rendered via GPU shaders."""

    def __init__(self, name: str, accent_color: tuple, shader_name: str, engine):
        """
        Args:
            name: Display name of the effect.
            accent_color: BGR color tuple for corner UI elements.
            shader_name: Name of the GLSL shader file (without .frag extension).
            engine: ShaderEngine instance for GPU rendering.
        """
        self.name = name
        self.accent_color = accent_color
        self.shader_name = shader_name
        self.engine = engine

    def generate(self, width: int, height: int, time: float, frame: np.ndarray = None) -> np.ndarray:
        """
        Generate the effect frame via GPU shader.

        Args:
            width: Output width in pixels.
            height: Output height in pixels.
            time: Elapsed time in seconds (for animation).
            frame: Optional webcam region (BGR). Converted to RGB for GPU.

        Returns:
            BGR numpy array of shape (height, width, 3), dtype uint8.
        """
        if width <= 0 or height <= 0:
            return np.zeros((max(height, 1), max(width, 1), 3), dtype=np.uint8)

        # Convert webcam frame BGR → RGB for the shader
        frame_rgb = None
        if frame is not None:
            resized = cv2.resize(frame, (width, height))
            frame_rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        # Render on GPU (returns RGB)
        result_rgb = self.engine.render(
            self.shader_name, width, height, time, frame_rgb
        )

        # Convert RGB → BGR for OpenCV
        result_bgr = cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR)
        return result_bgr
