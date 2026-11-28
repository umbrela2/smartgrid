import numpy as np
import pandas as pd
import pytest

from src.part_c.community import CommunityConfig
from src.part_c.data_interface import align_agent_outputs
from src.part_c.load_profile import get_profile
from src.part_c.pricing_agent import P_HIGH, P_LOW, PricingAgent, build_states, teacher_price
from src.part_c.scenario import (
    explain_cost,
    explain_peak,
    explain_pv,
    focus_day_hourly,
    run_simulation,
    solar_scan,
)
from src.part_c.simulation import simulate_period


def synthetic_aligned(days=3):
    day_index = pd.date_range("2014-01-01", periods=days)
    predictions = np.linspace(9.0, 11.0, days)
    a = pd.DataFrame({
        "day": day_index,
        "predicted_kwh_per_household": predictions,
        "actual_kwh_per_household": predictions + 0.2,
        "is_weekend": (day_index.day_of_week >= 5).astype(int),
        "split": "test",
    })
    rows = []
    for offset, day in enumerate(day_index):
        hours = pd.date_range(day, periods=24, freq="h")
        shape = np.clip(np.sin((np.arange(24) - 6) / 12 * np.pi), 0, None) * 0.05
        rows.append(pd.DataFrame({
            "timestamp": hours,
            "y_pred": shape + 0.001 * offset,
            "y_true": shape + 0.002 * offset,
            "split": "test",
        }))
    b = pd.concat(rows, ignore_index=True)
    return align_agent_outputs(a, b)


def trained_agent():
    profile, _ = get_profile()
    hours = np.arange(24)
    pv_unit = np.clip(np.sin((hours - 6) / 12 * np.pi), 0, None) * 0.3
    states, targets = [], []
    for scale in (0.5, 1.0, 1.5):
        for weekend in (False, True):
            demand = 100 * 10 * np.asarray(profile["weekend" if weekend else "weekday"]) * scale
            for level in (0, 3, 8):
                state = build_states(demand, pv_unit * level * 100, weekend)
                states.append(state)
                targets.append(teacher_price(state["net_rel"]))
    return PricingAgent().fit(pd.concat(states, ignore_index=True), np.concatenate(targets))


@pytest.fixture(scope="module")
def aligned():
    return synthetic_aligned()


@pytest.fixture(scope="module")
def agent():
    return trained_agent()


@pytest.fixture(scope="module")
def profile():
    return get_profile()[0]


def config(pv_units=3.0):
    return CommunityConfig(
        n_households=100,
        pv_units_per_household=pv_units,
        flex_share=0.2,
        sensitivity=0.5,
    )


def test_multi_day_simulation_uses_simulate_period(aligned, agent, profile):
    cfg = config()
    predictions = aligned.consumption["predicted_kwh_per_household"].to_numpy()
    direct = simulate_period(
        aligned.consumption,
        predictions,
        aligned.pv_actual,
        agent,
        profile,
        cfg,
        aligned.pv_forecast,
    )
    result = run_simulation(aligned, agent, profile, cfg)
    assert len(result.daily) == 3
    assert result.metrics["n_days"] == 3
    pd.testing.assert_frame_equal(result.daily, direct)
    for column in ("flat_peak_grid_kw", "dynamic_peak_grid_kw", "flat_cost_gbp",
                   "dynamic_cost_gbp", "flat_pv_self_use_pct", "dynamic_pv_self_use_pct",
                   "peak_reduction_pct"):
        assert column in result.daily.columns
        assert np.isfinite(result.daily[column]).all()


def test_metrics_use_aligned_b_forecast_and_actual(aligned, agent, profile):
    result = run_simulation(aligned, agent, profile, config())
    expected_mae = float(np.abs(aligned.pv_forecast.to_numpy() - aligned.pv_actual.to_numpy()).mean())
    assert result.metrics["b_forecast_mae_kwh"] == pytest.approx(expected_mae)
    assert result.metrics["n_days"] == len(aligned.consumption)
    assert result.metrics["a_predicted_kwh_per_household"] == pytest.approx(
        aligned.consumption["predicted_kwh_per_household"].mean()
    )


def test_focus_day_hourly_has_24_rows_and_price_bounds(aligned, agent, profile):
    day = aligned.days[1]
    hourly, summary = focus_day_hourly(aligned, day, agent, profile, config())
    assert len(hourly) == 24
    assert hourly["hour"].tolist() == list(range(24))
    assert hourly["price"].between(P_LOW, P_HIGH).all()
    assert hourly["price_flat"].nunique() == 1
    assert abs(float(hourly["shift"].sum())) < 1e-9
    assert "flat" in summary and "dynamic" in summary


def test_solar_scan_covers_current_and_default_levels(aligned, agent, profile):
    table = solar_scan(aligned, agent, profile, config(pv_units=5.0))
    levels = table["pv_units_per_household"].tolist()
    assert levels == sorted(levels)
    assert set(levels) == {0.0, 3.0, 5.0, 6.0, 10.0}
    zero = table.loc[table["pv_units_per_household"] == 0.0].iloc[0]
    assert zero["pv_self_use_pct"] == 0.0
    assert (table["peak_reduction_pct"] >= 0).all()
    assert np.isfinite(table["cost_change_pct"]).all()


def test_explanations_report_computed_values(aligned, agent, profile):
    result = run_simulation(aligned, agent, profile, config())
    hourly, _ = focus_day_hourly(aligned, aligned.days[-1], agent, profile, config())
    peak_text = explain_peak(result, hourly, aligned.days[-1])
    cost_text = explain_cost(result)
    pv_text = explain_pv(result)
    assert f"{result.metrics['flat_peak_kw']:.1f} kW" in peak_text
    assert "y_pred" in peak_text and "y_true" in peak_text
    assert f"{abs(result.metrics['cost_change_pct']):.1f}%" in cost_text
    assert f"{result.metrics['dynamic_pv_self_use_pct']:.1f}%" in pv_text


def test_empty_period_is_rejected(aligned, agent, profile):
    empty = aligned.select_period("2015-01-01", "2015-01-02")
    with pytest.raises(ValueError, match="No aligned test days"):
        run_simulation(empty, agent, profile, config())
