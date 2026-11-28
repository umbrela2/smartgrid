"""Backward-compatible imports for the canonical Part C pricing agent."""

from .part_c.pricing_agent import (
    P_HIGH,
    P_LOW,
    PV_LEVELS,
    STATE_COLS,
    TARIFFS,
    PricingAgent,
    build_states,
    build_training_set,
    main,
    price_level,
    teacher_price,
)

__all__ = [
    "P_HIGH",
    "P_LOW",
    "PV_LEVELS",
    "STATE_COLS",
    "TARIFFS",
    "PricingAgent",
    "build_states",
    "build_training_set",
    "main",
    "price_level",
    "teacher_price",
]

if __name__ == "__main__":
    main()
