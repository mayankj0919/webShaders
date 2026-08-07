"""
plasma.py — Plasma Nebula effect (GPU-accelerated).

Renders via shaders/plasma.frag — procedural cosmic plasma with sine wave
layering, HSV coloring, and sparkle particles.
"""

from .base import Effect


class PlasmaEffect(Effect):
    """Swirling cosmic plasma — GPU shader."""

    def __init__(self, engine):
        super().__init__(
            name="PLASMA NEBULA",
            accent_color=(255, 180, 50),  # Electric cyan-purple (BGR)
            shader_name="plasma",
            engine=engine,
        )
