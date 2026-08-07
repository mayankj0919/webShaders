"""
thermal.py — Thermal Scanner effect (GPU-accelerated).

Renders via shaders/thermal.frag — luminance-based INFERNO colormap
with Sobel edge glow, animated scan line, and grid overlay.
"""

from .base import Effect


class ThermalEffect(Effect):
    """Thermal/infrared vision — GPU shader."""

    def __init__(self, engine):
        super().__init__(
            name="THERMAL SCAN",
            accent_color=(40, 100, 255),  # Hot orange-red (BGR)
            shader_name="thermal",
            engine=engine,
        )
