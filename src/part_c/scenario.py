"""High-level Agent C scenarios built on the existing pricing agent and simulation.

The only inputs are the aligned Agent A / Agent B prediction CSVs. Every multi-day
scenario calls the existing ``simulate_period()``; single-day hourly detail calls the
existing ``simulate_day()``. No model is retrained here.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .community import CommunityConfig
from .data_interface import AlignedInputs
from .simulation import simulate_day, simulate_period


@dataclass
class SimulationResult:
    inputs: AlignedInputs
    config: CommunityConfig
    daily: pd.DataFrame
    metrics: dict[str, float | int | str]


def _safe_ratio_change(new: float, base: float) -> float:
    if not np.isfinite(base) or abs(base) < 1e-12:
        return float("nan")
    return float(100.0 * (new / base - 1.0))


def summarize_simulation(
    inputs: AlignedInputs,
    daily: pd.DataFrame,
    config: CommunityConfig,
) -> dict[str, float | int | str]:
    flat_peak = float(daily["flat_peak_grid_kw"].mean())
    dynamic_peak = float(daily["dynamic_peak_grid_kw"].mean())
    flat_cost = float(daily["flat_cost_gbp"].sum())
    dynamic_cost = float(daily["dynamic_cost_gbp"].sum())
    flat_import = float(daily["flat_grid_import_kwh"].sum())
    dynamic_import = float(daily["dynamic_grid_import_kwh"].sum())
    flat_self_use = float(daily["flat_pv_self_use_pct"].mean())
    dynamic_self_use = float(daily["dynamic_pv_self_use_pct"].mean())

    forecast = inputs.pv_forecast.to_numpy(dtype=float)
    actual = inputs.pv_actual.to_numpy(dtype=float)
    absolute_error = np.abs(forecast - actual)
    forecast_mae = float(absolute_error.mean())
    forecast_wmape = float(100.0 * absolute_error.sum() / max(float(actual.sum()), 1e-9))

    consumption = inputs.consumption
    predicted_mean = float(consumption["predicted_kwh_per_household"].mean())
    actual_mean = float("nan")
    consumption_mae = float("nan")
    if "actual_kwh_per_household" in consumption.columns:
        actual_values = consumption["actual_kwh_per_household"].to_numpy(dtype=float)
        predicted_values = consumption["predicted_kwh_per_household"].to_numpy(dtype=float)
        actual_mean = float(actual_values.mean())
        consumption_mae = float(np.mean(np.abs(predicted_values - actual_values)))

    metrics: dict[str, float | int | str] = {
        "n_days": int(len(daily)),
        "start": pd.Timestamp(daily["day"].iloc[0]).strftime("%Y-%m-%d"),
        "end": pd.Timestamp(daily["day"].iloc[-1]).strftime("%Y-%m-%d"),
        "households": int(config.n_households),
        "pv_units": float(config.pv_units_per_household),
        "flex_share": float(config.flex_share),
        "sensitivity": float(config.sensitivity),
        "flat_peak_kw": flat_peak,
        "dynamic_peak_kw": dynamic_peak,
        "peak_reduction_pct": float(daily["peak_reduction_pct"].mean()),
        "flat_cost_gbp": flat_cost,
        "dynamic_cost_gbp": dynamic_cost,
        "cost_change_pct": _safe_ratio_change(dynamic_cost, flat_cost),
        "flat_grid_import_kwh": flat_import,
        "dynamic_grid_import_kwh": dynamic_import,
        "grid_import_change_pct": _safe_ratio_change(dynamic_import, flat_import),
        "flat_pv_self_use_pct": flat_self_use,
        "dynamic_pv_self_use_pct": dynamic_self_use,
        "pv_self_use_delta_pct": dynamic_self_use - flat_self_use,
        "b_forecast_mae_kwh": forecast_mae,
        "b_forecast_wmape_pct": forecast_wmape,
        "a_predicted_kwh_per_household": predicted_mean,
        "a_actual_kwh_per_household": actual_mean,
        "a_consumption_mae_kwh": consumption_mae,
    }

    if "peak_reduction_oracle_pct" in daily.columns:
        metrics["oracle_peak_reduction_pct"] = float(daily["peak_reduction_oracle_pct"].mean())
    if "oracle_cost_gbp" in daily.columns:
        oracle_cost = float(daily["oracle_cost_gbp"].sum())
        metrics["oracle_cost_gbp"] = oracle_cost
        metrics["oracle_cost_change_pct"] = _safe_ratio_change(oracle_cost, flat_cost)

    return metrics


def run_simulation(
    inputs: AlignedInputs,
    agent,
    profile: dict,
    config: CommunityConfig,
) -> SimulationResult:
    if inputs.consumption.empty:
        raise ValueError("No aligned test days selected for the simulation.")
    predictions = inputs.consumption["predicted_kwh_per_household"].to_numpy(dtype=float)
    daily = simulate_period(
        inputs.consumption,
        predictions,
        inputs.pv_actual,
        agent,
        profile,
        config,
        inputs.pv_forecast,
    )
    if daily.empty:
        raise RuntimeError("simulate_period() returned no rows for the selected test days.")
    return SimulationResult(
        inputs=inputs,
        config=config,
        daily=daily,
        metrics=summarize_simulation(inputs, daily, config),
    )


def focus_day_hourly(
    inputs: AlignedInputs,
    day,
    agent,
    profile: dict,
    config: CommunityConfig,
) -> tuple[pd.DataFrame, dict]:
    timestamp = pd.Timestamp(day).normalize()
    row = inputs.consumption[inputs.consumption["day"] == timestamp]
    if row.empty:
        raise ValueError(f"{timestamp.date()} is not one of the selected aligned test days.")
    if timestamp not in inputs.pv_actual.index or timestamp not in inputs.pv_forecast.index:
        raise ValueError(f"Hourly Agent B data is not available for {timestamp.date()}.")
    record = row.iloc[0]
    hourly, summary = simulate_day(
        float(record["predicted_kwh_per_household"]),
        bool(int(record["is_weekend"])),
        inputs.pv_actual.loc[timestamp].to_numpy(dtype=float),
        agent,
        profile,
        config,
        inputs.pv_forecast.loc[timestamp].to_numpy(dtype=float),
    )
    flat_price = float(np.average(hourly["price"], weights=hourly["demand_flat"]))
    hourly = hourly.copy()
    hourly["price_flat"] = flat_price
    hourly["grid_flat"] = np.clip(hourly["demand_flat"] - hourly["pv"], 0.0, None)
    hourly["grid_dynamic"] = np.clip(hourly["demand_dynamic"] - hourly["pv"], 0.0, None)
    hourly["shift"] = hourly["demand_dynamic"] - hourly["demand_flat"]
    return hourly, summary


def solar_scan(
    inputs: AlignedInputs,
    agent,
    profile: dict,
    base_config: CommunityConfig,
    levels=(0.0, 3.0, 6.0, 10.0),
) -> pd.DataFrame:
    scan_levels = sorted({float(level) for level in levels} | {float(base_config.pv_units_per_household)})
    rows = []
    for level in scan_levels:
        scenario_config = replace(base_config, pv_units_per_household=level)
        result = run_simulation(inputs, agent, profile, scenario_config)
        metrics = result.metrics
        rows.append(
            {
                "pv_units_per_household": level,
                "peak_reduction_pct": metrics["peak_reduction_pct"],
                "oracle_peak_reduction_pct": metrics.get("oracle_peak_reduction_pct", float("nan")),
                "cost_change_pct": metrics["cost_change_pct"],
                "pv_self_use_pct": metrics["dynamic_pv_self_use_pct"],
                "pv_self_use_delta_pct": metrics["pv_self_use_delta_pct"],
                "grid_import_change_pct": metrics["grid_import_change_pct"],
                "dynamic_peak_kw": metrics["dynamic_peak_kw"],
                "flat_peak_kw": metrics["flat_peak_kw"],
            }
        )
    return pd.DataFrame(rows)


def explain_peak(result: SimulationResult, hourly: pd.DataFrame, focus_day) -> str:
    metrics = result.metrics
    flat_peak_hour = int(np.argmax(hourly["grid_flat"].to_numpy()))
    dynamic_peak_hour = int(np.argmax(hourly["grid_dynamic"].to_numpy()))
    highest_price_hour = int(np.argmax(hourly["price"].to_numpy()))
    lowest_price_hour = int(np.argmin(hourly["price"].to_numpy()))
    highest_price = float(hourly["price"].iloc[highest_price_hour])
    lowest_price = float(hourly["price"].iloc[lowest_price_hour])
    focus = pd.Timestamp(focus_day).strftime("%Y-%m-%d")

    return (
        f"Over the **{metrics['n_days']} aligned test days**, average daily peak grid "
        f"import falls from **{metrics['flat_peak_kw']:.1f} kW** with the flat tariff to "
        f"**{metrics['dynamic_peak_kw']:.1f} kW** with dynamic pricing "
        f"(**{metrics['peak_reduction_pct']:.1f}%** average daily reduction).\n\n"
        f"The pricing agent raises prices when net load is scarce and lowers them when "
        f"PV is abundant. With **{metrics['flex_share']:.0%}** of demand flexible and "
        f"price sensitivity **{metrics['sensitivity']:.1f}**, part of the flexible load "
        f"moves away from expensive hours. On **{focus}**, the flat-tariff grid peak is "
        f"at **{flat_peak_hour:02d}:00** and the dynamic-tariff grid peak is at "
        f"**{dynamic_peak_hour:02d}:00**. The highest dynamic price is "
        f"**{highest_price:.2f} p/kWh** at {highest_price_hour:02d}:00 and the lowest is "
        f"**{lowest_price:.2f} p/kWh** at {lowest_price_hour:02d}:00.\n\n"
        f"Agent B's forecast MAE over the same aligned test days is "
        f"**{metrics['b_forecast_mae_kwh']:.3f} kWh per reference PV unit** "
        f"({metrics['b_forecast_wmape_pct']:.1f}% WMAPE). Pricing decisions use B's "
        f"`y_pred`; the reported energy KPIs use B's `y_true`."
    )


def explain_cost(result: SimulationResult) -> str:
    metrics = result.metrics
    direction = "lower" if metrics["cost_change_pct"] < 0 else "higher"
    return (
        f"Total simulated community cost over **{metrics['n_days']} test days** is "
        f"**GBP {metrics['flat_cost_gbp']:.2f}** under the flat tariff and "
        f"**GBP {metrics['dynamic_cost_gbp']:.2f}** under dynamic pricing, which is "
        f"**{abs(metrics['cost_change_pct']):.1f}% {direction}**.\n\n"
        "The flat comparator is revenue-neutral by construction: its price is the "
        "demand-weighted average of the dynamic prices for the unshifted load. The cost "
        "difference therefore comes from demand response shifting flexible consumption "
        "towards cheaper hours, not from giving the dynamic tariff a higher average price."
    )


def explain_pv(result: SimulationResult) -> str:
    metrics = result.metrics
    return (
        f"With **{metrics['pv_units']:.1f} PV units per household**, PV self-consumption "
        f"averages **{metrics['dynamic_pv_self_use_pct']:.1f}%** under dynamic pricing "
        f"versus **{metrics['flat_pv_self_use_pct']:.1f}%** under the flat tariff "
        f"(**{metrics['pv_self_use_delta_pct']:+.1f} points**). The simulation uses "
        f"Agent B's `y_pred` to set prices and Agent B's `y_true` for the measured "
        f"self-consumption KPI."
    )


def explain_summary(result: SimulationResult) -> str:
    metrics = result.metrics
    return (
        f"**Scenario.** {metrics['n_days']} aligned test days "
        f"({metrics['start']} to {metrics['end']}), {metrics['households']} households, "
        f"{metrics['pv_units']:.1f} PV units per household, "
        f"{metrics['flex_share']:.0%} flexible demand, price sensitivity "
        f"{metrics['sensitivity']:.1f}.\n\n"
        f"**Peak.** Average daily peak grid import is {metrics['flat_peak_kw']:.1f} kW "
        f"flat versus {metrics['dynamic_peak_kw']:.1f} kW dynamic "
        f"({metrics['peak_reduction_pct']:.1f}% average reduction).\n\n"
        f"**Cost.** GBP {metrics['flat_cost_gbp']:.2f} flat versus "
        f"GBP {metrics['dynamic_cost_gbp']:.2f} dynamic "
        f"({metrics['cost_change_pct']:+.1f}%).\n\n"
        f"**PV self-use.** {metrics['flat_pv_self_use_pct']:.1f}% flat versus "
        f"{metrics['dynamic_pv_self_use_pct']:.1f}% dynamic "
        f"({metrics['pv_self_use_delta_pct']:+.1f} points).\n\n"
        f"**Agent B forecast.** MAE {metrics['b_forecast_mae_kwh']:.3f} kWh per "
        f"reference unit on the aligned test hours ({metrics['b_forecast_wmape_pct']:.1f}% WMAPE)."
    )
