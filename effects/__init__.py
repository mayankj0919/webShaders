"""
effects/__init__.py — Effect registry.

Maps pinch types to their corresponding visual effects.
"""

from hand_tracker import PINCH_INDEX, PINCH_MIDDLE, PINCH_RING
from .plasma import PlasmaEffect
from .glitch import GlitchEffect
from .thermal import ThermalEffect


def create_effects():
    """Create and return the effect registry mapping pinch types to effects."""
    return {
        PINCH_INDEX: PlasmaEffect(),
        PINCH_MIDDLE: GlitchEffect(),
        PINCH_RING: ThermalEffect(),
    }
