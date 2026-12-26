"""Focused tests for dashboard data shaping."""
import pandas as pd

from src.dashboard.data import (failed_calls, latest_alerts, latest_drift_metrics,
                                latest_forecast, latest_report)


def test_latest_forecast():
    frame = pd.DataFrame({
        "issue_time": ["2026-12-25T10:00:00Z", "2026-12-25T11:00:00Z",
                       "2026-12-25T11:00:00Z"],
        "target_time": ["2026-12-26T10:00:00Z", "2026-12-26T11:00:00Z",
                        "2026-12-26T11:00:00Z"],
        "metric": ["aqi", "temp_c", "aqi"],
    })
    assert set(latest_forecast(frame)["metric"]) == {"aqi", "temp_c"}


def test_latest_alerts_and_report():
    alerts = pd.DataFrame({
        "issue_hour_id": [1, 2, 2],
        "rule": ["aqi", "none", "heat"],
        "level": [1, 0, 2],
    })
    assert latest_alerts(alerts)["rule"].tolist() == ["heat"]

    reports = pd.DataFrame({
        "created_at": ["2026-12-25T10:00:00Z", "2026-12-25T11:00:00Z"],
        "headline": ["Old", "Latest"],
    })
    assert latest_report(reports)["headline"] == "Latest"


def test_latest_drift_and_failed_calls():
    drift = pd.DataFrame({
        "check_hour_id": [1, 1, 2],
        "kind": ["model", "data", "model"],
        "name": ["aqi", "temp_c", "aqi"],
    })
    assert len(latest_drift_metrics(drift)) == 1

    calls = pd.DataFrame({
        "called_at": ["2026-12-25T10:00:00Z", "2026-12-25T11:00:00Z"],
        "status": ["ok", "http_error"],
    })
    assert len(failed_calls(calls)) == 1
