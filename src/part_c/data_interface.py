"""Interfaces between Agent C and the exported prediction CSVs of Agents A and B.

Agent C never refits or re-runs Agent A or Agent B here. It reads their exported files:

    Agent A -> data/processed/pred_consumption.csv
    Agent B -> data/processed/pred_pv.csv

Only complete, compatible days from the chronological test split are handed to the
pricing simulation. Agent A's prediction drives demand and Agent B's forecast drives
the pricing decision; Agent B's measured values are used for evaluation only.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from ..utils import ROOT
from .pv_forecast import forecast_tables

A_PREDICTIONS_CSV = ROOT / "data" / "processed" / "pred_consumption.csv"
B_PREDICTIONS_CSV = ROOT / "data" / "processed" / "pred_pv.csv"

A_REQUIRED_COLUMNS = ("day", "predicted_kwh_per_household", "is_weekend", "split")
B_REQUIRED_COLUMNS = ("timestamp", "y_pred", "y_true", "split")
A_ALLOWED_SPLITS = ("train", "test")
B_ALLOWED_SPLITS = ("train", "val", "test")
TEST_SPLIT = "test"


class AgentDataError(RuntimeError):
    """Raised when an Agent A or Agent B prediction file cannot be used."""


@dataclass
class AgentFileStatus:
    agent: str
    path: Path
    exists: bool
    valid: bool = False
    rows: int = 0
    split_counts: dict[str, int] = field(default_factory=dict)
    date_start: pd.Timestamp | None = None
    date_end: pd.Timestamp | None = None
    test_rows: int = 0
    test_days: int = 0
    complete_test_days: int = 0
    error: str | None = None
    note: str | None = None


@dataclass(frozen=True)
class AlignedInputs:
    consumption: pd.DataFrame
    pv_forecast: pd.DataFrame
    pv_actual: pd.DataFrame
    a_path: Path
    b_path: Path
    a_total_rows: int
    b_total_rows: int
    a_test_rows: int
    b_test_rows: int
    a_test_days: int
    b_complete_test_days: int
    a_excluded_test_days: int
    b_excluded_complete_days: int

    @property
    def days(self) -> pd.DatetimeIndex:
        if self.consumption.empty:
            return pd.DatetimeIndex([])
        return pd.DatetimeIndex(pd.to_datetime(self.consumption["day"]))

    @property
    def n_days(self) -> int:
        return int(len(self.consumption))

    @property
    def is_empty(self) -> bool:
        return self.consumption.empty

    def select_period(self, start=None, end=None) -> "AlignedInputs":
        frame = self.consumption
        keep = pd.Series(True, index=frame.index)
        if start is not None:
            keep &= frame["day"] >= pd.Timestamp(start).normalize()
        if end is not None:
            keep &= frame["day"] <= pd.Timestamp(end).normalize()
        selected = frame[keep].sort_values("day").reset_index(drop=True)
        if selected.empty:
            return replace(
                self,
                consumption=selected,
                pv_forecast=self.pv_forecast.iloc[0:0],
                pv_actual=self.pv_actual.iloc[0:0],
            )
        days = selected["day"]
        return replace(
            self,
            consumption=selected,
            pv_forecast=self.pv_forecast.loc[days].copy(),
            pv_actual=self.pv_actual.loc[days].copy(),
        )


def _path_text(path: Path) -> str:
    return str(Path(path))


def _missing_file_message(agent: str, path: Path, required: tuple[str, ...]) -> str:
    columns = ", ".join(required)
    if agent == "A":
        return (
            f"Agent A prediction CSV not found: {_path_text(path)}\n"
            "Agent C does not generate or export Agent A predictions.\n"
            "Obtain pred_consumption.csv from the Agent A owner and copy it to "
            "data/processed/pred_consumption.csv\n"
            f"Expected file path: {_path_text(path)}\n"
            f"Required columns: {columns}"
        )
    return (
        f"Agent B prediction CSV not found: {_path_text(path)}\n"
        "Agent C does not recreate Agent B's LSTM. Copy the pred_pv.csv produced by "
        "Agent B's owner to this path.\n"
        f"Required columns: {columns}"
    )


def _read_required_csv(path: Path, agent: str, required: tuple[str, ...]) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise AgentDataError(_missing_file_message(agent, path, required))
    try:
        frame = pd.read_csv(path)
    except Exception as exc:
        raise AgentDataError(
            f"Agent {agent} prediction CSV could not be read: {path}\n{exc}"
        ) from exc
    if frame.empty:
        raise AgentDataError(f"Agent {agent} prediction CSV is empty: {path}")
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise AgentDataError(
            f"Agent {agent} prediction CSV is missing required columns: {missing}\n"
            f"File: {path}\nFound columns: {list(frame.columns)}\n"
            f"Required columns: {', '.join(required)}"
        )
    return frame


def _numeric_column(frame: pd.DataFrame, column: str, agent: str, path: Path) -> pd.Series:
    values = pd.to_numeric(frame[column], errors="coerce")
    if values.isna().any():
        bad = int(values.isna().sum())
        raise AgentDataError(
            f"Agent {agent} prediction CSV has {bad} non-numeric or missing values "
            f"in column '{column}'.\nFile: {path}"
        )
    array = values.to_numpy(dtype=float)
    if not np.isfinite(array).all():
        raise AgentDataError(
            f"Agent {agent} prediction CSV has non-finite values in column '{column}'.\n"
            f"File: {path}"
        )
    return values


def _split_column(frame: pd.DataFrame, agent: str, allowed: tuple[str, ...], path: Path) -> pd.Series:
    splits = frame["split"].astype(str).str.strip().str.lower()
    unexpected = sorted(set(splits.unique()) - set(allowed))
    if unexpected:
        raise AgentDataError(
            f"Agent {agent} prediction CSV contains unsupported split values: {unexpected}\n"
            f"File: {path}\nAllowed values: {', '.join(allowed)}"
        )
    return splits


def load_agent_a(path=A_PREDICTIONS_CSV) -> pd.DataFrame:
    path = Path(path)
    frame = _read_required_csv(path, "A", A_REQUIRED_COLUMNS)

    days = pd.to_datetime(frame["day"], errors="coerce")
    if days.isna().any():
        bad = int(days.isna().sum())
        raise AgentDataError(
            f"Agent A prediction CSV has {bad} invalid values in column 'day'.\nFile: {path}"
        )
    frame["day"] = days.dt.normalize()

    predictions = _numeric_column(frame, "predicted_kwh_per_household", "A", path)
    if (predictions < 0).any():
        raise AgentDataError(
            "Agent A prediction CSV contains negative predicted_kwh_per_household "
            f"values.\nFile: {path}"
        )
    frame["predicted_kwh_per_household"] = predictions

    weekend = _numeric_column(frame, "is_weekend", "A", path)
    if not weekend.isin([0, 1]).all():
        raise AgentDataError(
            "Agent A prediction CSV column 'is_weekend' must contain only 0 or 1.\n"
            f"File: {path}"
        )
    frame["is_weekend"] = weekend.astype(int)

    frame["split"] = _split_column(frame, "A", A_ALLOWED_SPLITS, path)

    duplicate_test_days = int(frame.loc[frame["split"] == TEST_SPLIT, "day"].duplicated().sum())
    if duplicate_test_days:
        raise AgentDataError(
            f"Agent A prediction CSV has {duplicate_test_days} duplicated test-day rows. "
            "The final evaluation expects exactly one row per test day.\n"
            f"File: {path}"
        )

    if "actual_kwh_per_household" in frame.columns:
        actual = _numeric_column(frame, "actual_kwh_per_household", "A", path)
        if (actual < 0).any():
            raise AgentDataError(
                "Agent A prediction CSV contains negative actual_kwh_per_household "
                f"values.\nFile: {path}"
            )
        frame["actual_kwh_per_household"] = actual

    if "n_households" in frame.columns:
        frame["n_households"] = pd.to_numeric(frame["n_households"], errors="coerce").astype("Int64")
    if "is_holiday" in frame.columns:
        frame["is_holiday"] = pd.to_numeric(frame["is_holiday"], errors="coerce")

    return frame.sort_values("day").reset_index(drop=True)


def load_agent_b(path=B_PREDICTIONS_CSV) -> pd.DataFrame:
    path = Path(path)
    frame = _read_required_csv(path, "B", B_REQUIRED_COLUMNS)

    timestamps = pd.to_datetime(frame["timestamp"], errors="coerce")
    if timestamps.isna().any():
        bad = int(timestamps.isna().sum())
        raise AgentDataError(
            f"Agent B prediction CSV has {bad} invalid values in column 'timestamp'.\n"
            f"File: {path}"
        )
    frame["timestamp"] = timestamps
    duplicate_timestamps = int(frame["timestamp"].duplicated().sum())
    if duplicate_timestamps:
        raise AgentDataError(
            f"Agent B prediction CSV has {duplicate_timestamps} duplicated hourly timestamps. "
            "Duplicate rows are rejected rather than averaged, because averaging would "
            "silently change Agent B's forecasts.\n"
            f"File: {path}"
        )

    predictions = _numeric_column(frame, "y_pred", "B", path)
    actual = _numeric_column(frame, "y_true", "B", path)
    if (actual < 0).any():
        raise AgentDataError(
            f"Agent B prediction CSV contains negative y_true values.\nFile: {path}"
        )
    frame["y_pred"] = predictions.clip(lower=0.0)
    frame["y_true"] = actual

    frame["split"] = _split_column(frame, "B", B_ALLOWED_SPLITS, path)

    return frame.sort_values("timestamp").reset_index(drop=True)


def _complete_hourly_tables(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if frame["timestamp"].duplicated().any():
        raise AgentDataError(
            "Agent B hourly predictions contain duplicated timestamps; refusing to average "
            "duplicate Agent B forecasts."
        )
    try:
        forecast, actual = forecast_tables(frame, TEST_SPLIT)
    except Exception as exc:
        raise AgentDataError(f"Agent B hourly predictions could not be reshaped: {exc}") from exc
    return forecast, actual


def align_agent_outputs(
    a_frame: pd.DataFrame,
    b_frame: pd.DataFrame,
    a_path: Path = A_PREDICTIONS_CSV,
    b_path: Path = B_PREDICTIONS_CSV,
) -> AlignedInputs:
    a_test = a_frame[a_frame["split"] == TEST_SPLIT].copy()
    b_test = b_frame[b_frame["split"] == TEST_SPLIT].copy()

    if a_test.empty:
        raise AgentDataError(
            "Agent A prediction CSV has no rows with split == 'test'.\n"
            f"File: {a_path}\nSplit counts: {a_frame['split'].value_counts().to_dict()}"
        )
    if b_test.empty:
        raise AgentDataError(
            "Agent B prediction CSV has no rows with split == 'test'.\n"
            f"File: {b_path}\nSplit counts: {b_frame['split'].value_counts().to_dict()}"
        )

    forecast, actual = _complete_hourly_tables(b_frame)
    if forecast.empty or actual.empty:
        raise AgentDataError(
            "Agent B prediction CSV has no complete 24-hour test days with both "
            "y_pred and y_true.\n"
            f"File: {b_path}"
        )

    a_test_days = pd.DatetimeIndex(a_test["day"].unique()).normalize().sort_values()
    common = a_test_days.intersection(forecast.index).intersection(actual.index)

    if len(common) == 0:
        a_min = a_test_days.min().date() if len(a_test_days) else "n/a"
        a_max = a_test_days.max().date() if len(a_test_days) else "n/a"
        b_min = forecast.index.min().date() if len(forecast.index) else "n/a"
        b_max = forecast.index.max().date() if len(forecast.index) else "n/a"
        raise AgentDataError(
            "No compatible complete test days between Agent A and Agent B.\n"
            f"Agent A test days: {len(a_test_days)} ({a_min} -> {a_max})\n"
            f"Agent B complete test days: {len(forecast)} ({b_min} -> {b_max})\n"
            "Both files must contain overlapping dates from the chronological test split, "
            "and Agent B must have all 24 hourly y_pred and y_true values for a day."
        )

    consumption = (
        a_test[a_test["day"].isin(common)]
        .sort_values("day")
        .reset_index(drop=True)
    )
    days = consumption["day"]
    pv_forecast = forecast.loc[days].copy()
    pv_actual = actual.loc[days].copy()
    pv_forecast.index.name = "day"
    pv_actual.index.name = "day"

    return AlignedInputs(
        consumption=consumption,
        pv_forecast=pv_forecast,
        pv_actual=pv_actual,
        a_path=Path(a_path),
        b_path=Path(b_path),
        a_total_rows=int(len(a_frame)),
        b_total_rows=int(len(b_frame)),
        a_test_rows=int(len(a_test)),
        b_test_rows=int(len(b_test)),
        a_test_days=int(len(a_test_days)),
        b_complete_test_days=int(len(forecast)),
        a_excluded_test_days=int(len(a_test_days) - len(common)),
        b_excluded_complete_days=int(len(forecast) - len(common)),
    )


def load_aligned_inputs(
    a_path=A_PREDICTIONS_CSV,
    b_path=B_PREDICTIONS_CSV,
) -> AlignedInputs:
    a_frame = load_agent_a(a_path)
    b_frame = load_agent_b(b_path)
    return align_agent_outputs(a_frame, b_frame, Path(a_path), Path(b_path))


def inspect_agent_a(path=A_PREDICTIONS_CSV) -> AgentFileStatus:
    path = Path(path)
    status = AgentFileStatus(agent="A", path=path, exists=path.exists())
    if not status.exists:
        status.error = _missing_file_message("A", path, A_REQUIRED_COLUMNS)
        return status
    try:
        frame = load_agent_a(path)
    except AgentDataError as exc:
        status.error = str(exc)
        return status
    status.valid = True
    status.rows = int(len(frame))
    status.split_counts = {str(key): int(value) for key, value in frame["split"].value_counts().items()}
    status.date_start = frame["day"].min()
    status.date_end = frame["day"].max()
    test = frame[frame["split"] == TEST_SPLIT]
    status.test_rows = int(len(test))
    status.test_days = int(test["day"].nunique())
    return status


def inspect_agent_b(path=B_PREDICTIONS_CSV) -> AgentFileStatus:
    path = Path(path)
    status = AgentFileStatus(agent="B", path=path, exists=path.exists())
    if not status.exists:
        status.error = _missing_file_message("B", path, B_REQUIRED_COLUMNS)
        return status
    try:
        frame = load_agent_b(path)
    except AgentDataError as exc:
        status.error = str(exc)
        return status
    status.valid = True
    status.rows = int(len(frame))
    status.split_counts = {str(key): int(value) for key, value in frame["split"].value_counts().items()}
    status.date_start = frame["timestamp"].min()
    status.date_end = frame["timestamp"].max()
    test = frame[frame["split"] == TEST_SPLIT]
    status.test_rows = int(len(test))
    status.test_days = int(test["timestamp"].dt.normalize().nunique())
    try:
        forecast, _ = _complete_hourly_tables(frame)
        status.complete_test_days = int(len(forecast))
    except AgentDataError as exc:
        status.note = str(exc)
    return status
