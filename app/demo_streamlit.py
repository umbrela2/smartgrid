"""Agent C - structured, form-based scenario configuration interface.

Agent C is a standalone, form-based Streamlit application. The user configures the
community scenario with real input widgets and clicks Run Simulation. Agent C
loads the exported Agent A and Agent B prediction CSVs, aligns their timestamps,
runs the existing pricing simulation with the saved pricing model, and displays
the results. Agent A and Agent B are never re-executed or retrained.
"""
from __future__ import annotations

import html
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.part_c.community import CommunityConfig
from src.part_c.data_interface import (
    A_PREDICTIONS_CSV,
    B_PREDICTIONS_CSV,
    AgentDataError,
    inspect_agent_a,
    inspect_agent_b,
    load_aligned_inputs,
)
from src.part_c.load_profile import get_profile
from src.part_c.pricing_agent import PricingAgent
from src.part_c.scenario import (
    explain_cost,
    explain_peak,
    explain_pv,
    explain_summary,
    focus_day_hourly,
    run_simulation,
    solar_scan,
)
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
from src.utils import MODELS, ROOT

BLUE = "#3B82F6"
ORANGE = "#22C55E"
ORANGE_DEEP = "#16A34A"
NAVY = "#07111F"
GRAY = "#94A3B8"
GREEN = "#22C55E"
RED = "#F87171"
AMBER = "#FBBF24"

MODEL_PATH = MODELS / "pricing_agent.joblib"
SOLAR_LEVELS = (0.0, 3.0, 6.0, 10.0)

OBJECTIVES = [
    ("compare", "Compare dynamic pricing with flat pricing"),
    ("peak", "Analyze peak demand reduction"),
    ("cost", "Analyze electricity cost"),
    ("pv", "Analyze PV self-consumption"),
]
OBJECTIVE_KEYS = [key for key, _ in OBJECTIVES]
OBJECTIVE_LABELS = dict(OBJECTIVES)


st.set_page_config(
    page_title="AGENT C - Dynamic Pricing",
    page_icon=":material/bolt:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        color-scheme: dark;
        --sg-bg: #07111F;
        --sg-panel: #101E30;
        --sg-panel-2: #14263B;
        --sg-border: #243B55;
        --sg-text: #E6F1FF;
        --sg-muted: #9CB0C8;
        --sg-blue: #3B82F6;
        --sg-green: #22C55E;
    }
    html, body, [data-testid="stAppViewContainer"], .stApp {
        background: var(--sg-bg) !important;
        color: var(--sg-text) !important;
    }
    [data-testid="stHeader"] { background: rgba(7, 17, 31, 0.92) !important; }
    [data-testid="stToolbar"], [data-testid="stDecoration"] { background: transparent !important; }
    .block-container { max-width: 1280px; padding-top: 1.4rem; padding-bottom: 4rem; }
    h1, h2, h3, h4, p, label, .stMarkdown, [data-testid="stCaptionContainer"] { color: var(--sg-text); }
    a { color: #60A5FA !important; }
    .sg-hero {
        background: linear-gradient(135deg, #10243B 0%, #0D302C 100%);
        border: 1px solid #24445D; border-radius: 20px;
        padding: 26px 30px 24px; margin-bottom: 20px;
        box-shadow: 0 16px 42px rgba(0, 0, 0, 0.24);
    }
    .sg-kicker { color: #60A5FA; font-size: 0.74rem; font-weight: 800; letter-spacing: 0.14em; text-transform: uppercase; margin-bottom: 8px; }
    .sg-hero h1 { color: #EAF3FF; font-size: 2.35rem; font-weight: 850; letter-spacing: 0.02em; margin: 0; line-height: 1.08; }
    .sg-hero p { color: #B8C9DD; margin: 10px 0 0; max-width: 820px; font-size: 0.98rem; }
    .sg-chip-row { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 16px; }
    .sg-chip { background: #142B40; border: 1px solid #2B4963; color: #DCEBFA; border-radius: 999px; padding: 5px 11px; font-size: 0.76rem; font-weight: 650; }
    .agent-card {
        background: linear-gradient(160deg, #12243A, #0E1B2C);
        border: 1px solid #263F59; border-top: 4px solid var(--agent);
        border-radius: 16px; padding: 18px 18px 16px; min-height: 178px;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.20);
    }
    .agent-top { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 12px; }
    .agent-badge { width: 34px; height: 34px; border-radius: 10px; display: inline-flex; align-items: center; justify-content: center; background: var(--agent); color: var(--badge-text, #FFFFFF); font-weight: 850; font-size: 0.92rem; }
    .agent-state { display: inline-flex; align-items: center; font-size: 0.66rem; font-weight: 800; letter-spacing: 0.08em; text-transform: uppercase; white-space: nowrap; }
    .sg-dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px; }
    .agent-card h3 { color: #E6F1FF; font-size: 1.02rem; margin: 0 0 3px; }
    .agent-role, .agent-detail { color: #A9BCD2; font-size: 0.79rem; line-height: 1.45; }
    .agent-role { margin-bottom: 12px; }
    div[data-testid="stMetric"] { background: linear-gradient(145deg, #142A41, #102033); border: 1px solid #29445F; border-left: 5px solid var(--sg-blue); border-radius: 13px; padding: 12px 14px; box-shadow: 0 8px 22px rgba(0, 0, 0, 0.18); }
    div[data-testid="stMetricLabel"] p { color: #A9BCD2 !important; font-weight: 650; }
    div[data-testid="stMetricValue"], div[data-testid="stMetricDelta"] { color: #E6F1FF !important; }
    section[data-testid="stSidebar"] { background: #0B1929 !important; border-right: 1px solid #243B55; }
    section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 { color: #E6F1FF !important; }
    [data-testid="stVerticalBlockBorderWrapper"], [data-testid="stExpander"], [data-testid="stPopover"] { background: #101E30; border-color: #29445F !important; border-radius: 12px; }
    [data-testid="stTextInput"] input, [data-testid="stNumberInput"] input, [data-testid="stDateInput"] input {
        background: #0B1929 !important; color: #E6F1FF !important; border: 1px solid #35516D !important; border-radius: 9px !important;
    }
    [data-baseweb="select"] > div, [data-baseweb="popover"] > div, [data-baseweb="menu"] { background: #102238 !important; color: #E6F1FF !important; border-color: #35516D !important; }
    [data-testid="stButton"] button, [data-testid="stFormSubmitButton"] button {
        background: linear-gradient(90deg, #2563EB, #16A34A) !important; color: #FFFFFF !important;
        border: 0 !important; border-radius: 10px !important; font-weight: 700 !important;
        transition: filter 0.15s ease, transform 0.15s ease;
    }
    [data-testid="stButton"] button:hover, [data-testid="stFormSubmitButton"] button:hover { filter: brightness(1.12); transform: translateY(-1px); }
    [data-testid="stTabs"] button { color: #A9BCD2 !important; }
    [data-testid="stTabs"] button[aria-selected="true"] { color: #60A5FA !important; border-bottom-color: #22C55E !important; }
    [data-testid="stDataFrame"], [data-testid="stTable"] { border: 1px solid #29445F; border-radius: 10px; overflow: hidden; }
    [data-testid="stAlert"] { border-radius: 10px; }
    hr { border-color: #29445F !important; }
    .sg-section { margin-top: 1.4rem; }
    @media (max-width: 900px) { .sg-hero { padding: 20px; } .sg-hero h1 { font-size: 1.85rem; } .agent-card { min-height: 150px; } }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="sg-hero">
        <div class="sg-kicker">Smart Grid</div>
        <h1>Agent C &ndash; Dynamic Pricing</h1>
        <p>
            Configure the community scenario with the structured controls in the sidebar, then
            click Run Simulation. Agent C reads the exported Agent A consumption forecast and
            Agent B solar PV forecast CSVs, aligns their timestamps, sets hourly dynamic prices
            with the saved pricing model, and evaluates the community simulation against a flat
            tariff. Agent A and Agent B are never re-executed or retrained.
        </p>
        <div class="sg-chip-row">
            <span class="sg-chip">Agent A &middot; Consumption forecast (CSV)</span>
            <span class="sg-chip">Agent B &middot; Solar PV forecast (CSV)</span>
            <span class="sg-chip">Agent C &middot; Dynamic pricing &amp; simulation</span>
            <span class="sg-chip">Structured form &middot; offline-capable</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def _load_pricing_agent(path_text: str, modified_ns: int, size_bytes: int):
    return PricingAgent.load(Path(path_text))


def _relative_path(path: Path) -> str:
    try:
        return str(Path(path).relative_to(ROOT))
    except ValueError:
        return str(path)


def _fmt_date(value) -> str:
    if value is None:
        return "n/a"
    return pd.Timestamp(value).strftime("%Y-%m-%d")


def _agent_card(
    letter: str,
    title: str,
    role: str,
    status: str,
    status_color: str,
    detail: str,
    color: str,
    badge_text: str = "#FFFFFF",
) -> str:
    return f"""
    <div class="agent-card" style="--agent:{color};--badge-text:{badge_text};">
        <div class="agent-top">
            <span class="agent-badge">{html.escape(letter)}</span>
            <span class="agent-state" style="color:{status_color};">
                <span class="sg-dot" style="background:{status_color};"></span>
                {html.escape(status)}
            </span>
        </div>
        <h3>{html.escape(title)}</h3>
        <div class="agent-role">{html.escape(role)}</div>
        <div class="agent-detail">{html.escape(detail)}</div>
    </div>
    """


def _daily_peak_chart(daily: pd.DataFrame):
    long = daily.melt(
        id_vars=["day"],
        value_vars=["flat_peak_grid_kw", "dynamic_peak_grid_kw"],
        var_name="tariff",
        value_name="peak_kw",
    )
    long["Tariff"] = long["tariff"].map(
        {"flat_peak_grid_kw": "Flat tariff", "dynamic_peak_grid_kw": "Dynamic pricing"}
    )
    return (
        alt.Chart(long)
        .mark_line(point=True, strokeWidth=2.6)
        .encode(
            x=alt.X("day:T", title=None),
            y=alt.Y("peak_kw:Q", title="Peak grid import (kW)"),
            color=alt.Color(
                "Tariff:N",
                scale=alt.Scale(domain=["Flat tariff", "Dynamic pricing"], range=[GRAY, BLUE]),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                alt.Tooltip("day:T", title="Day"),
                alt.Tooltip("Tariff:N", title="Tariff"),
                alt.Tooltip("peak_kw:Q", title="Peak kW", format=".2f"),
            ],
        )
        .properties(height=300)
    )


def _daily_self_use_chart(daily: pd.DataFrame):
    long = daily.melt(
        id_vars=["day"],
        value_vars=["flat_pv_self_use_pct", "dynamic_pv_self_use_pct"],
        var_name="tariff",
        value_name="self_use_pct",
    )
    long["Tariff"] = long["tariff"].map(
        {"flat_pv_self_use_pct": "Flat tariff", "dynamic_pv_self_use_pct": "Dynamic pricing"}
    )
    return (
        alt.Chart(long)
        .mark_line(point=True, strokeWidth=2.6)
        .encode(
            x=alt.X("day:T", title=None),
            y=alt.Y("self_use_pct:Q", title="PV self-use (%)"),
            color=alt.Color(
                "Tariff:N",
                scale=alt.Scale(domain=["Flat tariff", "Dynamic pricing"], range=[GRAY, BLUE]),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                alt.Tooltip("day:T", title="Day"),
                alt.Tooltip("Tariff:N", title="Tariff"),
                alt.Tooltip("self_use_pct:Q", title="Self-use %", format=".1f"),
            ],
        )
        .properties(height=300)
    )


def _power_chart(hourly: pd.DataFrame):
    long = hourly.melt(
        id_vars=["hour"],
        value_vars=["demand_flat", "demand_dynamic", "pv", "pv_forecast"],
        var_name="series",
        value_name="kwh",
    )
    labels = {
        "demand_flat": "Demand - flat",
        "demand_dynamic": "Demand - dynamic",
        "pv": "PV actual (evaluation)",
        "pv_forecast": "PV forecast (pricing input)",
    }
    long["Series"] = long["series"].map(labels)
    return (
        alt.Chart(long)
        .mark_line(strokeWidth=2.4)
        .encode(
            x=alt.X("hour:Q", title="Hour", axis=alt.Axis(values=list(range(0, 24, 2)))),
            y=alt.Y("kwh:Q", title="Energy (kWh per hour)"),
            color=alt.Color(
                "Series:N",
                scale=alt.Scale(
                    domain=list(labels.values()),
                    range=[GRAY, BLUE, ORANGE, ORANGE_DEEP],
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                alt.Tooltip("hour:Q", title="Hour"),
                alt.Tooltip("Series:N", title="Series"),
                alt.Tooltip("kwh:Q", title="kWh", format=".2f"),
            ],
        )
        .properties(height=310)
    )


def _price_chart(hourly: pd.DataFrame):
    flat_price = float(hourly["price_flat"].iloc[0])
    bars = (
        alt.Chart(hourly)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("hour:Q", title="Hour", axis=alt.Axis(values=list(range(0, 24, 2)))),
            y=alt.Y("price:Q", title="Dynamic price (p/kWh)"),
            color=alt.Color(
                "level:N",
                scale=alt.Scale(
                    domain=["Low", "Normal", "High"],
                    range=[BLUE, GRAY, ORANGE_DEEP],
                ),
                legend=alt.Legend(orient="top", title="Price level"),
            ),
            tooltip=[
                alt.Tooltip("hour:Q", title="Hour"),
                alt.Tooltip("price:Q", title="Dynamic p/kWh", format=".2f"),
                alt.Tooltip("level:N", title="Level"),
                alt.Tooltip("demand_dynamic:Q", title="Dynamic demand kWh", format=".2f"),
            ],
        )
    )
    rule = (
        alt.Chart(pd.DataFrame({"price_flat": [flat_price]}))
        .mark_rule(color=NAVY, strokeDash=[5, 4], strokeWidth=1.6)
        .encode(
            y="price_flat:Q",
            tooltip=[alt.Tooltip("price_flat:Q", title="Flat p/kWh", format=".2f")],
        )
    )
    return (bars + rule).properties(height=310)


def _shift_chart(hourly: pd.DataFrame):
    return (
        alt.Chart(hourly)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("hour:Q", title="Hour", axis=alt.Axis(values=list(range(0, 24, 2)))),
            y=alt.Y("shift:Q", title="Demand shifted (kWh/hour)"),
            color=alt.condition(
                alt.datum.shift < 0,
                alt.value(BLUE),
                alt.value(ORANGE_DEEP),
            ),
            tooltip=[
                alt.Tooltip("hour:Q", title="Hour"),
                alt.Tooltip("shift:Q", title="Shift kWh", format=".3f"),
                alt.Tooltip("price:Q", title="Dynamic p/kWh", format=".2f"),
            ],
        )
        .properties(height=310)
    )


def _grid_chart(hourly: pd.DataFrame):
    long = hourly.melt(
        id_vars=["hour"],
        value_vars=["grid_flat", "grid_dynamic"],
        var_name="series",
        value_name="kwh",
    )
    labels = {"grid_flat": "Grid import - flat tariff", "grid_dynamic": "Grid import - dynamic pricing"}
    long["Series"] = long["series"].map(labels)
    return (
        alt.Chart(long)
        .mark_line(point=True, strokeWidth=2.4)
        .encode(
            x=alt.X("hour:Q", title="Hour", axis=alt.Axis(values=list(range(0, 24, 2)))),
            y=alt.Y("kwh:Q", title="Grid import (kWh per hour)"),
            color=alt.Color(
                "Series:N",
                scale=alt.Scale(domain=list(labels.values()), range=[GRAY, BLUE]),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                alt.Tooltip("hour:Q", title="Hour"),
                alt.Tooltip("Series:N", title="Series"),
                alt.Tooltip("kwh:Q", title="kWh", format=".2f"),
            ],
        )
        .properties(height=310)
    )


def _solar_scan_charts(scan_table: pd.DataFrame):
    peak_long = scan_table.melt(
        id_vars=["pv_units_per_household"],
        value_vars=["peak_reduction_pct", "oracle_peak_reduction_pct"],
        var_name="series",
        value_name="pct",
    ).dropna()
    peak_long["Series"] = peak_long["series"].map(
        {
            "peak_reduction_pct": "B forecast",
            "oracle_peak_reduction_pct": "Perfect PV",
        }
    )
    peak = (
        alt.Chart(peak_long)
        .mark_line(point=True, strokeWidth=2.5)
        .encode(
            x=alt.X("pv_units_per_household:Q", title="PV units per household"),
            y=alt.Y("pct:Q", title="Average daily peak reduction (%)"),
            color=alt.Color(
                "Series:N",
                scale=alt.Scale(domain=["B forecast", "Perfect PV"], range=[BLUE, ORANGE_DEEP]),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                alt.Tooltip("pv_units_per_household:Q", title="PV units", format=".1f"),
                alt.Tooltip("Series:N", title="PV knowledge"),
                alt.Tooltip("pct:Q", title="Peak reduction %", format=".2f"),
            ],
        )
        .properties(height=290)
    )
    self_use = (
        alt.Chart(scan_table)
        .mark_line(point=True, strokeWidth=2.8, color=ORANGE)
        .encode(
            x=alt.X("pv_units_per_household:Q", title="PV units per household"),
            y=alt.Y("pv_self_use_pct:Q", title="PV self-use (%)"),
            tooltip=[
                alt.Tooltip("pv_units_per_household:Q", title="PV units", format=".1f"),
                alt.Tooltip("pv_self_use_pct:Q", title="Self-use %", format=".2f"),
            ],
        )
        .properties(height=290)
    )
    return peak, self_use


def _reset_to_defaults() -> None:
    """Button callback: restore the original defaults and clear previous results."""
    st.session_state["n_households"] = int(DEFAULT_SETTINGS["n_households"])
    st.session_state["pv_units_per_household"] = int(DEFAULT_SETTINGS["pv_units_per_household"])
    st.session_state["flex_pct"] = int(round(DEFAULT_SETTINGS["flex_share"] * 100))
    st.session_state["sensitivity"] = float(DEFAULT_SETTINGS["sensitivity"])
    st.session_state["objective"] = DEFAULT_OBJECTIVE
    st.session_state["show_solar_scan"] = False
    days = st.session_state.get("_available_dates") or []
    if days:
        st.session_state["date_start"] = days[max(0, len(days) - 7)]
        st.session_state["date_end"] = days[-1]
    st.session_state.pop("sim_results", None)
    st.session_state["form_notice"] = "Inputs reset to defaults. Click Run Simulation to compute results."


def _initialize_form_state(available_dates: list[date]) -> None:
    st.session_state.setdefault("n_households", int(DEFAULT_SETTINGS["n_households"]))
    st.session_state.setdefault("pv_units_per_household", int(DEFAULT_SETTINGS["pv_units_per_household"]))
    st.session_state.setdefault("flex_pct", int(round(DEFAULT_SETTINGS["flex_share"] * 100)))
    st.session_state.setdefault("sensitivity", float(DEFAULT_SETTINGS["sensitivity"]))
    st.session_state.setdefault("objective", DEFAULT_OBJECTIVE)
    st.session_state.setdefault("show_solar_scan", False)

    # Keep widget values in the exact types expected by the controls across reruns.
    st.session_state["n_households"] = int(st.session_state["n_households"])
    st.session_state["pv_units_per_household"] = int(st.session_state["pv_units_per_household"])
    st.session_state["flex_pct"] = int(st.session_state["flex_pct"])
    st.session_state["sensitivity"] = float(st.session_state["sensitivity"])

    if not available_dates:
        return
    first, last = available_dates[0], available_dates[-1]
    default_start = available_dates[max(0, len(available_dates) - 7)]
    default_end = last
    if not isinstance(st.session_state.get("date_start"), date):
        st.session_state["date_start"] = default_start
    if not isinstance(st.session_state.get("date_end"), date):
        st.session_state["date_end"] = default_end
    if not (first <= st.session_state["date_start"] <= last):
        st.session_state["date_start"] = default_start
    if not (first <= st.session_state["date_end"] <= last):
        st.session_state["date_end"] = default_end


def _form_signature(
    n_households: int,
    pv_units_per_household: int,
    flex_pct: int,
    sensitivity: float,
    objective: str,
    date_start: date | None,
    date_end: date | None,
    show_solar_scan: bool,
) -> tuple:
    return (
        n_households,
        pv_units_per_household,
        flex_pct,
        round(float(sensitivity), 6),
        objective,
        str(date_start),
        str(date_end),
        bool(show_solar_scan),
    )


# ---------------------------------------------------------------------------
# Agent status panel (read-only CSV availability)
# ---------------------------------------------------------------------------

agent_a_status = inspect_agent_a()
agent_b_status = inspect_agent_b()
model_exists = MODEL_PATH.exists()
inputs = None
alignment_error = None
if agent_a_status.valid and agent_b_status.valid:
    try:
        inputs = load_aligned_inputs()
    except AgentDataError as exc:
        alignment_error = str(exc)

data_error = None
if not agent_a_status.valid:
    data_error = agent_a_status.error
elif not agent_b_status.valid:
    data_error = agent_b_status.error
elif alignment_error is not None:
    data_error = alignment_error

model_error = None
agent = None
if not model_exists:
    model_error = (
        f"Pricing model not found: {MODEL_PATH}\n"
        "The interface does not train a replacement. Restore models/pricing_agent.joblib "
        "or run `python -m src.part_c.pricing_agent`."
    )
else:
    try:
        stat = MODEL_PATH.stat()
        agent = _load_pricing_agent(str(MODEL_PATH), stat.st_mtime_ns, stat.st_size)
    except Exception as exc:
        model_error = f"Pricing model could not be loaded: {MODEL_PATH}\n{exc}"

available_dates: list[date] = []
if inputs is not None and not inputs.is_empty:
    available_dates = [pd.Timestamp(day).date() for day in inputs.days]
st.session_state["_available_dates"] = available_dates

_initialize_form_state(available_dates)

st.subheader("Agent architecture")

agent_a_col, agent_b_col, agent_c_col = st.columns(3, gap="medium")

if not agent_a_status.exists:
    a_state, a_color, a_detail = "Missing CSV", RED, _relative_path(A_PREDICTIONS_CSV)
elif not agent_a_status.valid:
    a_state, a_color, a_detail = "Invalid CSV", RED, "See the error message below."
else:
    a_state, a_color = "CSV loaded", GREEN
    a_detail = (
        f"{agent_a_status.rows:,} rows | {agent_a_status.test_days} test days | "
        f"{_fmt_date(agent_a_status.date_start)} to {_fmt_date(agent_a_status.date_end)}"
    )

if not agent_b_status.exists:
    b_state, b_color, b_detail = "Missing CSV", RED, _relative_path(B_PREDICTIONS_CSV)
elif not agent_b_status.valid:
    b_state, b_color, b_detail = "Invalid CSV", RED, "See the error message below."
else:
    b_state, b_color = "CSV loaded", GREEN
    b_detail = (
        f"{agent_b_status.rows:,} hourly rows | "
        f"{agent_b_status.complete_test_days} complete test days | "
        "prediction CSV imported, never recreated"
    )

if not MODEL_PATH.exists():
    c_state, c_color, c_detail = "Model missing", RED, _relative_path(MODEL_PATH)
elif inputs is None:
    c_state, c_color, c_detail = "Waiting for A + B", AMBER, "Aligned test days are required."
else:
    c_state, c_color = "Ready", GREEN
    c_detail = (
        f"{_relative_path(MODEL_PATH)} | {inputs.n_days} aligned test days | "
        "existing simulation engine"
    )

with agent_a_col:
    st.markdown(
        _agent_card(
            "A",
            "Consumption Forecast",
            "External independent agent",
            a_state,
            a_color,
            a_detail,
            BLUE,
        ),
        unsafe_allow_html=True,
    )

with agent_b_col:
    st.markdown(
        _agent_card(
            "B",
            "Solar PV Forecast",
            "External independent agent",
            b_state,
            b_color,
            b_detail,
            ORANGE,
            badge_text=NAVY,
        ),
        unsafe_allow_html=True,
    )

with agent_c_col:
    st.markdown(
        _agent_card(
            "C",
            "Dynamic Pricing & Simulation",
            "Uses the two imported CSV files",
            c_state,
            c_color,
            c_detail,
            NAVY,
        ),
        unsafe_allow_html=True,
    )

if data_error:
    st.error(data_error)
    st.info(
        "This interface never re-runs Agent A or Agent B and never falls back to raw "
        "demand or recorded solar data. Restore the missing prediction file(s) above, "
        "then reload the page."
    )
if model_error:
    st.error(model_error)

# ---------------------------------------------------------------------------
# Scenario configuration (structured widgets only)
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Scenario configuration")
    if available_dates:
        st.caption(
            f"Compatible evaluation period: {available_dates[0]} to {available_dates[-1]} "
            f"({len(available_dates)} aligned days)"
        )
    else:
        st.warning(
            "The compatible evaluation period is unavailable until both Agent A and "
            "Agent B CSV files load successfully."
        )

    with st.container(border=True):
        st.subheader("Community")
        st.number_input(
            "Households",
            min_value=HOUSEHOLD_MIN,
            max_value=HOUSEHOLD_MAX,
            step=10,
            key="n_households",
            help=f"Positive integer between {HOUSEHOLD_MIN} and {HOUSEHOLD_MAX}.",
        )
        st.number_input(
            "PV units per household",
            min_value=int(PV_UNITS_MIN),
            max_value=int(PV_UNITS_MAX),
            step=1,
            key="pv_units_per_household",
            help=f"Non-negative integer between {int(PV_UNITS_MIN)} and {int(PV_UNITS_MAX)}.",
        )
        st.slider(
            "Flexible demand (%)",
            min_value=int(FLEX_MIN * 100),
            max_value=int(FLEX_MAX * 100),
            step=5,
            key="flex_pct",
            help="Share of daily consumption that can be shifted by the price signal.",
        )
        st.slider(
            "Price sensitivity",
            min_value=float(SENSITIVITY_MIN),
            max_value=float(SENSITIVITY_MAX),
            step=0.1,
            key="sensitivity",
            help="How strongly flexible load reacts to price (0 ignores price, 1 is strongest).",
        )

    with st.container(border=True):
        st.subheader("Simulation period")
        date_errors: list[str] = []
        if available_dates:
            date_left, date_right = st.columns(2)
            with date_left:
                st.date_input(
                    "Start date",
                    min_value=available_dates[0],
                    max_value=available_dates[-1],
                    key="date_start",
                )
            with date_right:
                st.date_input(
                    "End date",
                    min_value=available_dates[0],
                    max_value=available_dates[-1],
                    key="date_end",
                )
            selected_start = st.session_state.get("date_start")
            selected_end = st.session_state.get("date_end")
            if selected_start is not None and selected_end is not None:
                if selected_start > selected_end:
                    date_errors.append("End date must be on or after the start date.")
                else:
                    aligned_in_range = [day for day in available_dates if selected_start <= day <= selected_end]
                    if not aligned_in_range:
                        date_errors.append(
                            "No complete aligned evaluation days fall inside the selected period. "
                            "Choose a period that contains at least one compatible day."
                        )
            st.caption(
                f"Selectable period: {available_dates[0]} to {available_dates[-1]}. "
                "Dates outside this compatible evaluation period cannot be selected."
            )
        else:
            st.info("Date controls become available when both CSV files load successfully.")
        for message in date_errors:
            st.error(message)

    with st.container(border=True):
        st.subheader("Simulation objective")
        st.selectbox(
            "Objective",
            options=OBJECTIVE_KEYS,
            format_func=lambda key: OBJECTIVE_LABELS[key],
            key="objective",
        )

    st.checkbox(
        "Run solar penetration scan",
        key="show_solar_scan",
        help="Also evaluates the selected period at 0, 3, 6 and 10 PV units per household.",
    )

    st.divider()
    run_button = st.button("Run Simulation", type="primary", use_container_width=True)
    st.button("Reset to Defaults", on_click=_reset_to_defaults, use_container_width=True)

    st.caption(f"Agent A: {_relative_path(A_PREDICTIONS_CSV)}")
    st.caption(f"Agent B: {_relative_path(B_PREDICTIONS_CSV)}")
    st.caption(f"Agent C model: {_relative_path(MODEL_PATH)}")

# ---------------------------------------------------------------------------
# Validate inputs and run the existing simulation engine on demand
# ---------------------------------------------------------------------------

n_households = int(st.session_state["n_households"])
pv_units_per_household = int(st.session_state["pv_units_per_household"])
flex_pct = int(st.session_state["flex_pct"])
sensitivity = float(st.session_state["sensitivity"])
objective = st.session_state["objective"]
show_solar_scan = bool(st.session_state["show_solar_scan"])
date_start = st.session_state.get("date_start")
date_end = st.session_state.get("date_end")

input_errors: list[str] = []
if not (HOUSEHOLD_MIN <= n_households <= HOUSEHOLD_MAX):
    input_errors.append(
        f"Households must be a whole number between {HOUSEHOLD_MIN} and {HOUSEHOLD_MAX}."
    )
if not (PV_UNITS_MIN <= pv_units_per_household <= PV_UNITS_MAX):
    input_errors.append(
        f"PV units per household must be a whole number between "
        f"{int(PV_UNITS_MIN)} and {int(PV_UNITS_MAX)}."
    )
if not (FLEX_MIN * 100 <= flex_pct <= FLEX_MAX * 100):
    input_errors.append(
        f"Flexible demand must be between {int(FLEX_MIN * 100)}% and {int(FLEX_MAX * 100)}%."
    )
if not (SENSITIVITY_MIN <= sensitivity <= SENSITIVITY_MAX):
    input_errors.append(
        f"Price sensitivity must be between {SENSITIVITY_MIN:.1f} and {SENSITIVITY_MAX:.1f}."
    )
if objective not in OBJECTIVE_KEYS:
    input_errors.append("Select one of the supported simulation objectives.")

if input_errors:
    with st.sidebar:
        for message in input_errors:
            st.error(message)

signature = _form_signature(
    n_households,
    pv_units_per_household,
    flex_pct,
    sensitivity,
    objective,
    date_start,
    date_end,
    show_solar_scan,
)

profile, profile_source = get_profile()
stored = st.session_state.get("sim_results")
stored_matches = bool(stored) and stored.get("signature") == signature
data_ready = (
    inputs is not None
    and not inputs.is_empty
    and data_error is None
    and model_error is None
    and agent is not None
)
run_error = None

if run_button:
    validation_errors = list(input_errors) + list(date_errors)
    if data_error:
        validation_errors.append(data_error)
    if model_error:
        validation_errors.append(model_error)
    if not available_dates:
        validation_errors.append("No compatible aligned evaluation days are available.")
    if date_start is None or date_end is None:
        validation_errors.append("Select a start date and an end date.")
    elif available_dates and not (available_dates[0] <= date_start <= available_dates[-1]):
        validation_errors.append(
            f"Start date must be inside {available_dates[0]} to {available_dates[-1]}."
        )
    elif available_dates and not (available_dates[0] <= date_end <= available_dates[-1]):
        validation_errors.append(
            f"End date must be inside {available_dates[0]} to {available_dates[-1]}."
        )

    if validation_errors:
        st.session_state.pop("sim_results", None)
        run_error = "Simulation was not run. Please fix the following:\n- " + "\n- ".join(
            dict.fromkeys(validation_errors)
        )
    else:
        try:
            selected_inputs = inputs.select_period(date_start, date_end)
            if selected_inputs.is_empty:
                st.session_state.pop("sim_results", None)
                run_error = (
                    "Simulation was not run: no complete aligned evaluation days fall inside "
                    f"{date_start} to {date_end}."
                )
            else:
                config = CommunityConfig(
                    n_households=n_households,
                    pv_units_per_household=float(pv_units_per_household),
                    flex_share=flex_pct / 100.0,
                    sensitivity=sensitivity,
                )
                simulation = run_simulation(selected_inputs, agent, profile, config)
                focus_day = pd.Timestamp(selected_inputs.days[-1]).normalize()
                hourly, _ = focus_day_hourly(
                    selected_inputs, focus_day, agent, profile, config
                )
                scan_table = (
                    solar_scan(selected_inputs, agent, profile, config, SOLAR_LEVELS)
                    if show_solar_scan
                    else None
                )
                st.session_state["sim_results"] = {
                    "signature": signature,
                    "simulation": simulation,
                    "hourly": hourly,
                    "scan_table": scan_table,
                    "focus_day": focus_day,
                    "selected_inputs": selected_inputs,
                    "config": config,
                    "profile_source": profile_source,
                    "objective": objective,
                }
        except Exception as exc:
            st.session_state.pop("sim_results", None)
            run_error = f"Simulation failed: {exc}"

if run_error:
    st.error(run_error)

notice = st.session_state.pop("form_notice", None)
if notice:
    st.success(notice)

if not data_ready:
    if data_error or model_error:
        pass
    else:
        st.info("Waiting for the Agent A and Agent B CSV files and the saved pricing model.")
    st.stop()

if run_button and run_error:
    st.stop()

stored = st.session_state.get("sim_results")
stored_matches = bool(stored) and stored.get("signature") == signature

if not stored_matches:
    if stored is not None:
        st.info(
            "The scenario inputs changed since the last simulation. The previous results are "
            "hidden because they do not belong to the current inputs. Click Run Simulation "
            "to compute new results."
        )
    else:
        st.info(
            "Configure the scenario in the sidebar and click Run Simulation. Agent C will "
            "compute results from the exported Agent A and Agent B prediction files."
        )
    with st.expander("Data sources and alignment"):
        st.markdown(
            f"**Agent A:** `{_relative_path(A_PREDICTIONS_CSV)}`  \n"
            f"**Agent B:** `{_relative_path(B_PREDICTIONS_CSV)}`  \n"
            f"**Agent C model:** `{_relative_path(MODEL_PATH)}`"
        )
        if available_dates:
            st.caption(
                f"Compatible evaluation period: {available_dates[0]} to {available_dates[-1]} "
                f"({len(available_dates)} aligned days)."
            )
        if agent_a_status.valid:
            st.caption(
                f"Agent A: {agent_a_status.rows:,} rows, split counts "
                f"{agent_a_status.split_counts}, {agent_a_status.test_days} test days."
            )
        if agent_b_status.valid:
            st.caption(
                f"Agent B: {agent_b_status.rows:,} hourly rows, split counts "
                f"{agent_b_status.split_counts}, {agent_b_status.complete_test_days} "
                "complete test days."
            )
    st.stop()

simulation = stored["simulation"]
hourly = stored["hourly"]
scan_table = stored["scan_table"]
focus_day = stored["focus_day"]
selected_inputs = stored["selected_inputs"]
config = stored["config"]
profile_source = stored["profile_source"]
objective = stored["objective"]
metrics = simulation.metrics

# ---------------------------------------------------------------------------
# Results dashboard
# ---------------------------------------------------------------------------

st.markdown('<div class="sg-section"></div>', unsafe_allow_html=True)
st.subheader("Results dashboard")
st.caption(
    f"{metrics['n_days']} aligned evaluation days ({_fmt_date(metrics['start'])} to "
    f"{_fmt_date(metrics['end'])}) | {metrics['households']} households | "
    f"{metrics['pv_units']:g} PV units/household | {metrics['flex_share']:.0%} flexible demand | "
    f"sensitivity {metrics['sensitivity']:.1f} | hourly shape: {profile_source} | "
    f"objective: {OBJECTIVE_LABELS[objective]}"
)

m1, m2, m3, m4, m5, m6 = st.columns(6)
m1.metric(
    "Peak grid import (dynamic)",
    f"{metrics['dynamic_peak_kw']:.1f} kW",
    f"flat: {metrics['flat_peak_kw']:.1f} kW",
    delta_color="off",
)
m2.metric(
    "Peak demand reduction",
    f"{metrics['peak_reduction_pct']:.1f}%",
    f"{metrics['flat_peak_kw']:.1f} to {metrics['dynamic_peak_kw']:.1f} kW",
    delta_color="off",
)
m3.metric(
    "Community cost",
    f"GBP {metrics['dynamic_cost_gbp']:.2f}",
    f"flat: GBP {metrics['flat_cost_gbp']:.2f}",
    delta_color="off",
)
m4.metric(
    "Cost change",
    f"{metrics['cost_change_pct']:+.1f}%",
    "dynamic vs flat",
    delta_color="off",
)
m5.metric(
    "PV self-consumption",
    f"{metrics['dynamic_pv_self_use_pct']:.1f}%",
    f"{metrics['pv_self_use_delta_pct']:+.1f} points vs flat",
    delta_color="off",
)
m6.metric(
    "Total grid import",
    f"{metrics['dynamic_grid_import_kwh']:.1f} kWh",
    f"flat: {metrics['flat_grid_import_kwh']:.1f} kWh",
    delta_color="off",
)

comparison = pd.DataFrame(
    {
        "Metric": [
            "Average peak grid import (kW)",
            "Grid import per day (kWh)",
            "Total grid import (kWh)",
            "PV self-use (%)",
            "Community cost over period (GBP)",
        ],
        "Flat tariff": [
            f"{metrics['flat_peak_kw']:.2f}",
            f"{metrics['flat_grid_import_kwh'] / metrics['n_days']:.2f}",
            f"{metrics['flat_grid_import_kwh']:.2f}",
            f"{metrics['flat_pv_self_use_pct']:.2f}",
            f"{metrics['flat_cost_gbp']:.2f}",
        ],
        "Dynamic pricing": [
            f"{metrics['dynamic_peak_kw']:.2f}",
            f"{metrics['dynamic_grid_import_kwh'] / metrics['n_days']:.2f}",
            f"{metrics['dynamic_grid_import_kwh']:.2f}",
            f"{metrics['dynamic_pv_self_use_pct']:.2f}",
            f"{metrics['dynamic_cost_gbp']:.2f}",
        ],
        "Change": [
            f"{100.0 * (metrics['dynamic_peak_kw'] / metrics['flat_peak_kw'] - 1.0):+.2f}%",
            f"{metrics['grid_import_change_pct']:+.2f}%",
            f"{metrics['grid_import_change_pct']:+.2f}%",
            f"{metrics['pv_self_use_delta_pct']:+.2f} points",
            f"{metrics['cost_change_pct']:+.2f}%",
        ],
    }
)

st.markdown('<div class="sg-section"></div>', unsafe_allow_html=True)
st.subheader("Dynamic versus flat tariff")
st.dataframe(comparison, hide_index=True, width="stretch")
st.caption(
    "Peaks, daily import and self-use are averaged over the selected days; community "
    "cost and total grid import are summed over the period. The flat comparator is "
    "revenue-neutral: its price is the demand-weighted average of the dynamic prices "
    "for the unshifted load."
)

daily_left, daily_right = st.columns(2)
with daily_left:
    st.markdown("**Daily peak grid import**")
    st.altair_chart(_daily_peak_chart(simulation.daily), width="stretch")
with daily_right:
    st.markdown("**Daily PV self-consumption**")
    st.altair_chart(_daily_self_use_chart(simulation.daily), width="stretch")

st.markdown('<div class="sg-section"></div>', unsafe_allow_html=True)
st.subheader("Analysis summary")
focus_label = _fmt_date(focus_day)
focus_row = selected_inputs.consumption[
    selected_inputs.consumption["day"] == pd.Timestamp(focus_day).normalize()
]
focus_prediction = (
    float(focus_row["predicted_kwh_per_household"].iloc[0]) if not focus_row.empty else float("nan")
)
st.caption(
    f"Agent A prediction for focus day {focus_label}: {focus_prediction:.2f} kWh per household. "
    "Dynamic prices use Agent B y_pred; energy KPIs use Agent B y_true."
)

if objective == "peak":
    explanation = explain_peak(simulation, hourly, focus_day)
elif objective == "cost":
    explanation = explain_cost(simulation)
elif objective == "pv":
    explanation = explain_pv(simulation)
else:
    explanation = explain_summary(simulation)
st.markdown(explanation)

st.markdown('<div class="sg-section"></div>', unsafe_allow_html=True)
st.subheader(f"Focus day: {focus_label}")
st.caption(
    f"Agent A prediction for this day: {focus_prediction:.2f} kWh per household. "
    "Dynamic prices use Agent B y_pred; energy KPIs use Agent B y_true."
)

tab_energy, tab_grid, tab_prices, tab_response, tab_table = st.tabs(
    ["PV vs demand", "Grid import", "Hourly prices", "Demand response", "Hourly table"]
)
with tab_energy:
    if hourly is None or hourly.empty:
        st.info("No hourly detail is available.")
    else:
        st.altair_chart(_power_chart(hourly), width="stretch")
with tab_grid:
    if hourly is None or hourly.empty:
        st.info("No hourly detail is available.")
    else:
        st.altair_chart(_grid_chart(hourly), width="stretch")
        st.caption(
            "Grid import is community demand minus PV production, floored at zero, for the "
            "focus day. The dynamic curve reflects the demand shifted by the price signal."
        )
with tab_prices:
    if hourly is None or hourly.empty:
        st.info("No hourly detail is available.")
    else:
        st.altair_chart(_price_chart(hourly), width="stretch")
        st.caption(
            f"The dashed line is the revenue-neutral flat tariff "
            f"({hourly['price_flat'].iloc[0]:.2f} p/kWh). Bars are colored by the "
            "pricing agent's low, normal and high price levels."
        )
with tab_response:
    if hourly is None or hourly.empty:
        st.info("No hourly detail is available.")
    else:
        st.altair_chart(_shift_chart(hourly), width="stretch")
        st.caption(
            "Negative bars are demand shifted away from expensive hours; positive bars "
            "are demand moved into cheaper hours. The flexible share preserves daily energy."
        )
with tab_table:
    if hourly is None or hourly.empty:
        st.info("No hourly detail is available.")
    else:
        table = hourly[
            [
                "hour",
                "price",
                "price_flat",
                "level",
                "demand_flat",
                "demand_dynamic",
                "shift",
                "pv",
                "pv_forecast",
                "grid_flat",
                "grid_dynamic",
            ]
        ].copy()
        table["hour"] = table["hour"].map(lambda value: f"{int(value):02d}:00")
        table = table.rename(
            columns={
                "hour": "Hour",
                "price": "Dynamic p/kWh",
                "price_flat": "Flat p/kWh",
                "level": "Level",
                "demand_flat": "Demand flat kWh",
                "demand_dynamic": "Demand dynamic kWh",
                "shift": "Shift kWh",
                "pv": "PV actual kWh",
                "pv_forecast": "PV forecast kWh",
                "grid_flat": "Grid flat kWh",
                "grid_dynamic": "Grid dynamic kWh",
            }
        )
        st.dataframe(
            table,
            hide_index=True,
            width="stretch",
            column_config={
                "Dynamic p/kWh": st.column_config.NumberColumn(format="%.2f"),
                "Flat p/kWh": st.column_config.NumberColumn(format="%.2f"),
                "Demand flat kWh": st.column_config.NumberColumn(format="%.2f"),
                "Demand dynamic kWh": st.column_config.NumberColumn(format="%.2f"),
                "Shift kWh": st.column_config.NumberColumn(format="%.3f"),
                "PV actual kWh": st.column_config.NumberColumn(format="%.2f"),
                "PV forecast kWh": st.column_config.NumberColumn(format="%.2f"),
                "Grid flat kWh": st.column_config.NumberColumn(format="%.2f"),
                "Grid dynamic kWh": st.column_config.NumberColumn(format="%.2f"),
            },
        )
        st.caption(
            f"Agent A: {focus_prediction:.2f} kWh/household for this day. "
            "PV actual is used for measured KPIs; PV forecast is used by the pricing agent."
        )

if show_solar_scan:
    st.markdown('<div class="sg-section"></div>', unsafe_allow_html=True)
    st.subheader("Solar penetration scan")
    if scan_table is None or scan_table.empty:
        st.info("The solar penetration scan is not available for the current selection.")
    else:
        st.caption(
            f"Same {metrics['n_days']} aligned evaluation days, same households and flexibility, "
            "varying only PV units per household. B forecast is used for pricing decisions; "
            "B actual values are used for evaluation."
        )
        scan_peak, scan_self = st.columns(2)
        peak_chart, self_chart = _solar_scan_charts(scan_table)
        with scan_peak:
            st.markdown("**Peak reduction versus PV penetration**")
            st.altair_chart(peak_chart, width="stretch")
        with scan_self:
            st.markdown("**PV self-use versus PV penetration**")
            st.altair_chart(self_chart, width="stretch")
        scan_display = scan_table.copy()
        scan_display = scan_display.rename(
            columns={
                "pv_units_per_household": "PV units/household",
                "peak_reduction_pct": "Peak reduction % (B forecast)",
                "oracle_peak_reduction_pct": "Peak reduction % (perfect PV)",
                "cost_change_pct": "Cost change %",
                "pv_self_use_pct": "PV self-use % (dynamic)",
                "pv_self_use_delta_pct": "Self-use change vs flat (points)",
                "grid_import_change_pct": "Grid import change %",
                "dynamic_peak_kw": "Dynamic peak kW",
                "flat_peak_kw": "Flat peak kW",
            }
        )
        st.dataframe(scan_display.round(2), hide_index=True, width="stretch")

st.markdown('<div class="sg-section"></div>', unsafe_allow_html=True)
with st.expander("Data sources, alignment and assumptions"):
    st.markdown(
        f"**Agent A prediction file:** `{_relative_path(inputs.a_path)}`  \n"
        f"**Agent B prediction file:** `{_relative_path(inputs.b_path)}`  \n"
        f"**Agent C pricing model:** `{_relative_path(MODEL_PATH)}`  \n"
        f"**Hourly demand shape:** {profile_source}"
    )
    st.markdown(
        f"- Agent A: {inputs.a_total_rows:,} rows, {inputs.a_test_rows:,} test rows, "
        f"{inputs.a_test_days} test days, split counts {agent_a_status.split_counts}.\n"
        f"- Agent B: {inputs.b_total_rows:,} hourly rows, {inputs.b_test_rows:,} test rows, "
        f"{inputs.b_complete_test_days} complete test days, split counts "
        f"{agent_b_status.split_counts}.\n"
        f"- Aligned and used: **{inputs.n_days} complete test days**.\n"
        f"- Excluded Agent A test days without complete B data: "
        f"{inputs.a_excluded_test_days}.\n"
        f"- Excluded Agent B complete test days without A data: "
        f"{inputs.b_excluded_complete_days}.\n"
        f"- Selected period: **{_fmt_date(metrics['start'])} to {_fmt_date(metrics['end'])}**."
    )
    st.markdown(
        "Agent C reads only the exported CSV outputs. Agent A and Agent B models are not "
        "re-executed, refitted or approximated in this interface. Training and validation "
        "rows are excluded from the final evaluation. `y_pred` is used for pricing "
        "decisions and `y_true` for measured evaluation. Missing files produce an error, "
        "not a fallback."
    )
    preview_columns = [
        "day",
        "predicted_kwh_per_household",
        "is_weekend",
        "actual_kwh_per_household",
    ]
    preview_columns = [column for column in preview_columns if column in inputs.consumption.columns]
    st.markdown("**Aligned input preview**")
    st.dataframe(
        inputs.consumption[preview_columns].head(10),
        hide_index=True,
        width="stretch",
    )

st.caption(
    "Agent A and Agent B outputs are consumed through data/processed/pred_consumption.csv "
    "and data/processed/pred_pv.csv. The pricing model is preserved at "
    "models/pricing_agent.joblib. This is a simulation of dynamic-pricing effects, not a "
    "controller of a real grid. All scenario inputs are set with structured controls; "
    "Agent C computes every price and metric."
)
