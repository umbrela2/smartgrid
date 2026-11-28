"""Regression tests for the preserved Agent C analytics and bundled assets.

The expected values below were recorded from the original implementation before
the interface was converted to a structured form. They must not change.
"""
import hashlib
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from src.part_c.community import CommunityConfig
from src.part_c.data_interface import load_aligned_inputs
from src.part_c.load_profile import get_profile
from src.part_c.pricing_agent import P_HIGH, P_LOW, PricingAgent, build_states
from src.part_c.scenario import run_simulation
from src.utils import MODELS, ROOT

A_CSV = ROOT / "data" / "processed" / "pred_consumption.csv"
B_CSV = ROOT / "data" / "processed" / "pred_pv.csv"
MODEL = MODELS / "pricing_agent.joblib"

EXPECTED_SHA256 = {
    A_CSV: "f5acdb50a0b89919655f9cb769b39cf3d5de43ee1ff14fbe8c31040d09c236e9",
    B_CSV: "f84b39552e74af89bc9dc4f2e2c8a4b52f4987fc056de7d3f54f4fc357f39465",
    MODEL: "516efcdd4709b20480dde51c4506a7ba36cdb34252b43b71bc3abdffc26d4b89",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_agent_outputs_and_pricing_model_are_byte_identical():
    for path, expected in EXPECTED_SHA256.items():
        assert path.exists(), f"Required asset missing: {path}"
        assert _sha256(path) == expected, f"{path} changed byte-for-byte"


def test_shipped_csvs_align_to_the_documented_evaluation_period():
    inputs = load_aligned_inputs()
    assert inputs.n_days == 123
    assert str(inputs.days[0].date()) == "2013-10-28"
    assert str(inputs.days[-1].date()) == "2014-02-27"
    assert list(inputs.consumption.columns)[:4] == [
        "timestamp",
        "day",
        "predicted_kwh_per_household",
        "actual_kwh_per_household",
    ]
    assert list(inputs.pv_forecast.columns) == list(range(24))
    assert list(inputs.pv_actual.columns) == list(range(24))


def test_saved_pricing_model_loads_and_stays_within_tariff_bounds():
    agent = PricingAgent.load(MODEL)
    states = build_states(np.full(24, 10.0), np.zeros(24), False)
    prices = agent.predict(states)
    assert prices.shape == (24,)
    assert np.isfinite(prices).all()
    assert float(prices.min()) >= P_LOW - 1e-9
    assert float(prices.max()) <= P_HIGH + 1e-9


def test_default_full_period_results_match_recorded_baseline():
    inputs = load_aligned_inputs()
    agent = PricingAgent.load(MODEL)
    profile, _ = get_profile()
    result = run_simulation(inputs, agent, profile, CommunityConfig())
    metrics = result.metrics

    assert metrics["n_days"] == 123
    assert metrics["start"] == "2013-10-28"
    assert metrics["end"] == "2014-02-27"
    assert metrics["flat_peak_kw"] == pytest.approx(88.0610350602, abs=1e-9)
    assert metrics["dynamic_peak_kw"] == pytest.approx(77.6142187179, abs=1e-9)
    assert metrics["peak_reduction_pct"] == pytest.approx(11.8735577392, abs=1e-9)
    assert metrics["flat_cost_gbp"] == pytest.approx(35502.3187768389, abs=1e-8)
    assert metrics["dynamic_cost_gbp"] == pytest.approx(32476.762377588, abs=1e-8)
    assert metrics["cost_change_pct"] == pytest.approx(-8.5221374363, abs=1e-9)
    assert metrics["flat_grid_import_kwh"] == pytest.approx(128588.9090470355, abs=1e-8)
    assert metrics["dynamic_grid_import_kwh"] == pytest.approx(128477.0967792399, abs=1e-8)
    assert metrics["flat_pv_self_use_pct"] == pytest.approx(99.0299574755, abs=1e-9)
    assert metrics["dynamic_pv_self_use_pct"] == pytest.approx(99.4181590084, abs=1e-9)
    assert metrics["pv_self_use_delta_pct"] == pytest.approx(0.3882015329, abs=1e-9)
    assert metrics["b_forecast_mae_kwh"] == pytest.approx(0.0034733778441231504, abs=1e-12)


def test_default_last_seven_days_results_match_recorded_baseline():
    inputs = load_aligned_inputs()
    selected = inputs.select_period(date(2014, 2, 21), date(2014, 2, 27))
    agent = PricingAgent.load(MODEL)
    profile, _ = get_profile()
    result = run_simulation(selected, agent, profile, CommunityConfig())
    metrics = result.metrics

    assert metrics["n_days"] == 7
    assert metrics["start"] == "2014-02-21"
    assert metrics["end"] == "2014-02-27"
    assert metrics["flat_peak_kw"] == pytest.approx(82.946982174, abs=1e-9)
    assert metrics["dynamic_peak_kw"] == pytest.approx(72.7670533228, abs=1e-9)
    assert metrics["peak_reduction_pct"] == pytest.approx(12.2803729465, abs=1e-9)
    assert metrics["flat_cost_gbp"] == pytest.approx(1786.5559171161, abs=1e-9)
    assert metrics["dynamic_cost_gbp"] == pytest.approx(1627.6017363661, abs=1e-9)
    assert metrics["cost_change_pct"] == pytest.approx(-8.8972407316, abs=1e-9)
    assert metrics["dynamic_pv_self_use_pct"] == pytest.approx(93.1606717204, abs=1e-9)
