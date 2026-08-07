"""
effects/__init__.py — Effect registry.

Maps pinch types to their corresponding GPU-accelerated visual effects.
"""

from hand_tracker import PINCH_INDEX, PINCH_MIDDLE, PINCH_RING
from .plasma import PlasmaEffect
from .glitch import GlitchEffect
from .thermal import ThermalEffect


def create_effects(engine):
    """
    Create and return the effect registry mapping pinch types to effects.

    Args:
        engine: ShaderEngine instance for GPU rendering.
    """
    return {
        PINCH_INDEX: PlasmaEffect(engine),
        PINCH_MIDDLE: GlitchEffect(engine),
        PINCH_RING: ThermalEffect(engine),
    }
