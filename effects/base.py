"""
base.py — Abstract base class for all visual effects.
"""

from abc import ABC, abstractmethod
import numpy as np


class Effect(ABC):
    """Base class for visual effects rendered inside the hand window."""

    def __init__(self, name: str, accent_color: tuple):
        """
        Args:
            name: Display name of the effect.
            accent_color: BGR color tuple for corner UI elements.
        """
        self.name = name
        self.accent_color = accent_color

    @abstractmethod
    def generate(self, width: int, height: int, time: float, frame: np.ndarray = None) -> np.ndarray:
        """
        Generate the effect frame.

        Args:
            width: Output width in pixels.
            height: Output height in pixels.
            time: Elapsed time in seconds (for animation).
            frame: Optional webcam region (for effects that process camera input).

        Returns:
            BGR numpy array of shape (height, width, 3), dtype uint8.
        """
        pass
