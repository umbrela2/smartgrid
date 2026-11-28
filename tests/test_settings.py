from src.part_c.community import CommunityConfig
from src.part_c.settings import (
    DEFAULT_OBJECTIVE,
    DEFAULT_SETTINGS,
    FLEX_MAX,
    FLEX_MIN,
    HOUSEHOLD_MAX,
    HOUSEHOLD_MIN,
    PV_UNITS_MAX,
    PV_UNITS_MIN,
    SENSITIVITY_MAX,
    SENSITIVITY_MIN,
)


def test_defaults_match_the_existing_community_configuration():
    config = CommunityConfig()
    assert config.n_households == DEFAULT_SETTINGS["n_households"]
    assert config.pv_units_per_household == DEFAULT_SETTINGS["pv_units_per_household"]
    assert config.flex_share == DEFAULT_SETTINGS["flex_share"]
    assert config.sensitivity == DEFAULT_SETTINGS["sensitivity"]
    assert DEFAULT_OBJECTIVE == "compare"


def test_supported_ranges_are_the_existing_ranges():
    assert (HOUSEHOLD_MIN, HOUSEHOLD_MAX) == (10, 1000)
    assert (PV_UNITS_MIN, PV_UNITS_MAX) == (0.0, 10.0)
    assert (FLEX_MIN, FLEX_MAX) == (0.0, 0.5)
    assert (SENSITIVITY_MIN, SENSITIVITY_MAX) == (0.0, 1.0)


def test_defaults_are_inside_the_supported_ranges():
    assert HOUSEHOLD_MIN <= DEFAULT_SETTINGS["n_households"] <= HOUSEHOLD_MAX
    assert PV_UNITS_MIN <= DEFAULT_SETTINGS["pv_units_per_household"] <= PV_UNITS_MAX
    assert FLEX_MIN <= DEFAULT_SETTINGS["flex_share"] <= FLEX_MAX
    assert SENSITIVITY_MIN <= DEFAULT_SETTINGS["sensitivity"] <= SENSITIVITY_MAX
