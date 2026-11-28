"""Supported scenario ranges and defaults for the Agent C form interface.

These constants mirror the validated ranges of the existing Agent C simulation.
The Streamlit form uses them directly; no natural-language parsing is performed.
"""
from __future__ import annotations

HOUSEHOLD_MIN, HOUSEHOLD_MAX = 10, 1000
PV_UNITS_MIN, PV_UNITS_MAX = 0.0, 10.0
FLEX_MIN, FLEX_MAX = 0.0, 0.5
SENSITIVITY_MIN, SENSITIVITY_MAX = 0.0, 1.0

DEFAULT_SETTINGS = {
    "n_households": 100,
    "pv_units_per_household": 3.0,
    "flex_share": 0.20,
    "sensitivity": 0.5,
}

DEFAULT_OBJECTIVE = "compare"
