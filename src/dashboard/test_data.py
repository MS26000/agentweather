"""Focused tests for dashboard data shaping."""
import pandas as pd

from src.dashboard.data import (drift_health, failed_calls, forecast_timeline,
                                latest_alerts, latest_drift_event,
                                latest_drift_metrics, latest_explanations,
                                latest_feature_time,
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


def test_timeline_freshness_and_drift_health():
    ledger = pd.DataFrame({
        "issue_time": ["2026-12-25T10:00:00Z", "2026-12-25T11:00:00Z"],
        "metric": ["aqi", "aqi"],
        "forecast": [100.0, 110.0],
        "persistence": [90.0, 95.0],
        "model": ["ridge", "ridge"],
    })
    assert len(forecast_timeline(ledger, "aqi")) == 2

    features = pd.DataFrame({"ts_utc": ["2026-12-25T10:00:00Z"]})
    assert latest_feature_time(features).hour == 10

    drift = pd.DataFrame({
        "check_hour_id": [1, 1],
        "score": [0.4, 0.9],
        "threshold": [1.0, 1.0],
        "drifted": [0, 0],
    })
    assert drift_health(drift)[0] == "Watch"

    events = pd.DataFrame({
        "event_time": ["2026-12-25T10:00:00Z", "2026-12-25T11:00:00Z"],
        "action": ["none", "training_requested"],
    })
    assert latest_drift_event(events)["action"] == "training_requested"


def test_latest_explanations():
    frame = pd.DataFrame({
        "created_at": ["2026-12-25T10:00:00Z", "2026-12-25T11:00:00Z",
                       "2026-12-25T11:00:00Z"],
        "metric": ["aqi", "aqi", "temp_c"],
        "rank": [1, 1, 1],
        "feature": ["old", "aqi_feature", "temp_feature"],
    })
    latest = latest_explanations(frame)
    assert set(latest["metric"]) == {"aqi", "temp_c"}
