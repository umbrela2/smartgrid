import numpy as np
import pandas as pd
import pytest

from src.part_c.data_interface import (
    AgentDataError,
    align_agent_outputs,
    inspect_agent_a,
    inspect_agent_b,
    load_agent_a,
    load_agent_b,
    load_aligned_inputs,
)

A_COLUMNS = ["timestamp", "day", "predicted_kwh_per_household", "actual_kwh_per_household",
             "error_kwh_per_household", "split", "n_households", "is_weekend", "is_holiday"]


def a_frame(days, split="test", predictions=None):
    days = pd.to_datetime(list(days))
    predictions = np.asarray(predictions if predictions is not None else np.linspace(8.0, 12.0, len(days)))
    actual = predictions + 0.25
    return pd.DataFrame({
        "timestamp": days.strftime("%Y-%m-%d 00:00:00"),
        "day": days.strftime("%Y-%m-%d"),
        "predicted_kwh_per_household": predictions,
        "actual_kwh_per_household": actual,
        "error_kwh_per_household": predictions - actual,
        "split": split,
        "n_households": 100,
        "is_weekend": (days.day_of_week >= 5).astype(int),
        "is_holiday": 0,
    })


def b_frame(day, split="test", hours=24, offset=0.0):
    day = pd.Timestamp(day).normalize()
    timestamps = pd.date_range(day, periods=hours, freq="h")
    base = np.linspace(0.01, 0.20, hours) + offset
    return pd.DataFrame({
        "timestamp": timestamps,
        "y_pred": base,
        "y_true": base + 0.01,
        "split": split,
    })


def write_a(path, frame):
    frame.to_csv(path, index=False)
    return path


def write_b(path, frame):
    frame.to_csv(path, index=False)
    return path


def test_load_agent_a_normalises_and_preserves_csv_values(tmp_path):
    frame = a_frame(pd.date_range("2014-01-01", periods=4), predictions=[8.5, 9.25, 10.0, 11.75])
    path = write_a(tmp_path / "pred_consumption.csv", frame)
    loaded = load_agent_a(path)
    assert list(loaded["predicted_kwh_per_household"]) == [8.5, 9.25, 10.0, 11.75]
    assert loaded["day"].dt.hour.eq(0).all()
    assert loaded["day"].is_monotonic_increasing
    assert loaded["is_weekend"].isin([0, 1]).all()
    assert set(loaded["split"]) == {"test"}


def test_load_agent_a_accepts_required_columns_only(tmp_path):
    frame = a_frame(pd.date_range("2014-02-01", periods=3))
    minimal = frame[["day", "predicted_kwh_per_household", "is_weekend", "split"]]
    loaded = load_agent_a(write_a(tmp_path / "a.csv", minimal))
    assert len(loaded) == 3
    assert "actual_kwh_per_household" not in loaded.columns


def test_missing_agent_a_file_is_explicit(tmp_path):
    missing = tmp_path / "pred_consumption.csv"
    with pytest.raises(AgentDataError, match="pred_consumption.csv") as exc:
        load_agent_a(missing)
    message = str(exc.value)
    assert "Required columns" in message
    assert "day, predicted_kwh_per_household, is_weekend, split" in message
    assert "does not generate or export Agent A predictions" in message
    assert "Agent A owner" in message
    assert "data/processed/pred_consumption.csv" in message
    assert "src.part_a" not in message
    assert "export_predictions" not in message
    assert "python -m" not in message
    status = inspect_agent_a(missing)
    assert not status.exists
    assert status.error == message


def test_agent_a_missing_required_column(tmp_path):
    frame = a_frame(pd.date_range("2014-01-01", periods=2)).drop(columns=["is_weekend"])
    with pytest.raises(AgentDataError, match="is_weekend"):
        load_agent_a(write_a(tmp_path / "a.csv", frame))


def test_agent_a_rejects_non_numeric_prediction(tmp_path):
    frame = a_frame(pd.date_range("2014-01-01", periods=2))
    frame["predicted_kwh_per_household"] = frame["predicted_kwh_per_household"].astype(object)
    frame.loc[0, "predicted_kwh_per_household"] = "broken"
    with pytest.raises(AgentDataError, match="non-numeric"):
        load_agent_a(write_a(tmp_path / "a.csv", frame))


def test_agent_a_rejects_duplicate_test_days(tmp_path):
    frame = a_frame(pd.date_range("2014-01-01", periods=2))
    duplicated = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(AgentDataError, match="duplicated test-day"):
        load_agent_a(write_a(tmp_path / "a.csv", duplicated))


def test_agent_a_allows_duplicate_training_rows_but_test_alignment_is_unique(tmp_path):
    train = a_frame(pd.date_range("2013-12-01", periods=1), split="train")
    train = pd.concat([train, train], ignore_index=True)
    test = a_frame(pd.date_range("2014-01-01", periods=1), split="test")
    frame = pd.concat([train, test], ignore_index=True)
    loaded = load_agent_a(write_a(tmp_path / "a.csv", frame))
    assert len(loaded) == 3
    assert loaded.loc[loaded["split"] == "test", "day"].is_unique


def test_load_agent_b_clips_negative_forecast_and_keeps_actual(tmp_path):
    frame = b_frame("2014-01-01")
    frame.loc[0, "y_pred"] = -0.5
    loaded = load_agent_b(write_b(tmp_path / "pred_pv.csv", frame))
    assert loaded["y_pred"].min() == 0.0
    assert loaded.loc[0, "y_true"] == pytest.approx(0.02)


def test_agent_b_rejects_duplicate_timestamps_instead_of_averaging(tmp_path):
    frame = b_frame("2014-01-01")
    duplicated = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(AgentDataError, match="duplicated hourly timestamps"):
        load_agent_b(write_b(tmp_path / "b.csv", duplicated))


def test_missing_agent_b_file_is_explicit(tmp_path):
    with pytest.raises(AgentDataError, match="pred_pv.csv") as exc:
        load_agent_b(tmp_path / "pred_pv.csv")
    assert "does not recreate Agent B's LSTM" in str(exc.value)
    assert "Required columns" in str(exc.value)


def test_agent_b_missing_required_column(tmp_path):
    frame = b_frame("2014-01-01").drop(columns=["y_true"])
    with pytest.raises(AgentDataError, match="y_true"):
        load_agent_b(write_b(tmp_path / "b.csv", frame))


def test_alignment_uses_only_complete_test_days_shared_by_both_agents(tmp_path):
    a_days = pd.date_range("2014-01-01", periods=5)
    a = load_agent_a(write_a(tmp_path / "a.csv", a_frame(a_days, predictions=[1, 2, 3, 4, 5])))
    frames = [
        b_frame("2014-01-01", split="val"),
        b_frame("2014-01-02", split="test"),
        b_frame("2014-01-03", split="test"),
        b_frame("2014-01-04", split="test"),
        b_frame("2014-01-05", split="test", hours=10),
        b_frame("2013-12-31", split="train"),
    ]
    b = load_agent_b(write_b(tmp_path / "b.csv", pd.concat(frames, ignore_index=True)))
    aligned = align_agent_outputs(a, b, tmp_path / "a.csv", tmp_path / "b.csv")

    expected_days = pd.DatetimeIndex(pd.to_datetime(["2014-01-02", "2014-01-03", "2014-01-04"]))
    assert list(aligned.days) == list(expected_days)
    assert aligned.n_days == 3
    assert aligned.a_test_days == 5
    assert aligned.b_complete_test_days == 3
    assert aligned.a_excluded_test_days == 2
    assert aligned.b_excluded_complete_days == 0
    assert list(aligned.consumption["predicted_kwh_per_household"]) == [2.0, 3.0, 4.0]


def test_aligned_tables_are_exact_b_csv_values_not_recomputed(tmp_path):
    a_days = pd.date_range("2014-01-01", periods=3)
    a = load_agent_a(write_a(tmp_path / "a.csv", a_frame(a_days, predictions=[9.1, 9.2, 9.3])))
    b = load_agent_b(write_b(tmp_path / "b.csv", b_frame("2014-01-02")))
    aligned = align_agent_outputs(a, b, tmp_path / "a.csv", tmp_path / "b.csv")
    day = pd.Timestamp("2014-01-02")
    assert list(aligned.pv_forecast.columns) == list(range(24))
    np.testing.assert_allclose(aligned.pv_forecast.loc[day].to_numpy(), b["y_pred"].to_numpy())
    np.testing.assert_allclose(aligned.pv_actual.loc[day].to_numpy(), b["y_true"].to_numpy())
    assert aligned.consumption.iloc[0]["predicted_kwh_per_household"] == 9.2


def test_alignment_reports_no_common_days(tmp_path):
    a = load_agent_a(write_a(tmp_path / "a.csv", a_frame(pd.date_range("2014-01-01", periods=1))))
    b = load_agent_b(write_b(tmp_path / "b.csv", b_frame("2014-02-01")))
    with pytest.raises(AgentDataError, match="No compatible complete test days"):
        align_agent_outputs(a, b, tmp_path / "a.csv", tmp_path / "b.csv")


def test_select_period_keeps_tables_in_sync(tmp_path):
    a = a_frame(pd.date_range("2014-01-01", periods=4))
    b = pd.concat([b_frame(day) for day in pd.date_range("2014-01-01", periods=4)], ignore_index=True)
    aligned = load_aligned_inputs(
        write_a(tmp_path / "a.csv", a),
        write_b(tmp_path / "b.csv", b),
    )
    selected = aligned.select_period("2014-01-02", "2014-01-03")
    assert selected.n_days == 2
    assert selected.consumption["day"].tolist() == [pd.Timestamp("2014-01-02"), pd.Timestamp("2014-01-03")]
    assert selected.pv_forecast.index.equals(pd.DatetimeIndex(selected.consumption["day"]))
    assert selected.pv_actual.index.equals(selected.pv_forecast.index)
    empty = aligned.select_period("2015-01-01", "2015-01-02")
    assert empty.is_empty


def test_inspect_statuses_report_real_file_availability(tmp_path):
    a_path = write_a(tmp_path / "a.csv", a_frame(pd.date_range("2014-01-01", periods=3)))
    b_path = write_b(
        tmp_path / "b.csv",
        pd.concat([b_frame("2014-01-01"), b_frame("2014-01-02", hours=8)], ignore_index=True),
    )
    a_status = inspect_agent_a(a_path)
    b_status = inspect_agent_b(b_path)
    assert a_status.exists and a_status.valid and a_status.rows == 3
    assert a_status.test_days == 3
    assert b_status.exists and b_status.valid and b_status.rows == 32
    assert b_status.complete_test_days == 1
    missing = inspect_agent_b(tmp_path / "missing.csv")
    assert not missing.exists and not missing.valid and "pred_pv.csv" in missing.error
