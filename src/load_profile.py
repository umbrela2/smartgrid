"""Backward-compatible imports for the canonical Part C load profile helpers."""

from .part_c.load_profile import (
    PROFILE_CSV,
    _fallback,
    build_profile_from_blocks,
    get_profile,
    main,
)

__all__ = [
    "PROFILE_CSV",
    "_fallback",
    "build_profile_from_blocks",
    "get_profile",
    "main",
]

if __name__ == "__main__":
    main()
