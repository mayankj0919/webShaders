"""
glitch.py — Digital Glitch effect (GPU-accelerated).

Renders via shaders/glitch.frag — CRT/VHS distortion with RGB channel
separation, scanlines, block displacement, and noise grain.
"""

from .base import Effect


class GlitchEffect(Effect):
    """CRT/VHS-style digital glitch — GPU shader."""

    def __init__(self, engine):
        super().__init__(
            name="DIGITAL GLITCH",
            accent_color=(80, 255, 80),  # Neon green (BGR)
            shader_name="glitch",
            engine=engine,
        )
