"""Read and shape AgentWeather data for the Streamlit dashboard."""
import pandas as pd

GROUPS = {
    "forecast": ("forecast_ledger", 1),
    "alerts": ("alert_log", 1),
    "reports": ("report_log", 1),
    "drift_metrics": ("drift_metrics", 1),
    "drift_events": ("drift_log", 1),
    "calls": ("agent_call_log", 1),
}


def read_group(fs, name, version):
    """Read one feature group, returning (frame, error) for dashboard diagnostics."""
    try:
        return fs.get_feature_group(name, version=version).read(online=True), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def load_data(fs):
    data, errors = {}, {}
    for key, (name, version) in GROUPS.items():
        frame, error = read_group(fs, name, version)
        data[key] = frame
        if error:
            errors[key] = error
    return data, errors


def latest_forecast(frame):
    if frame is None or frame.empty:
        return None
    out = frame.copy()
    out["issue_time"] = pd.to_datetime(out["issue_time"], utc=True)
    out["target_time"] = pd.to_datetime(out["target_time"], utc=True)
    latest = out["issue_time"].max()
    return out[out["issue_time"] == latest].sort_values("metric")


def latest_alerts(frame):
    if frame is None or frame.empty:
        return None
    out = frame.copy()
    latest = out["issue_hour_id"].max()
    return out[(out["issue_hour_id"] == latest) & (out["rule"] != "none")].sort_values(
        "level", ascending=False)


def latest_report(frame):
    if frame is None or frame.empty:
        return None
    out = frame.copy()
    out["created_at"] = pd.to_datetime(out["created_at"], utc=True)
    return out.loc[out["created_at"].idxmax()]


def latest_drift_metrics(frame):
    if frame is None or frame.empty:
        return None
    out = frame.copy()
    latest = out["check_hour_id"].max()
    return out[out["check_hour_id"] == latest].sort_values(["kind", "name"])


def failed_calls(frame):
    if frame is None or frame.empty:
        return None
    out = frame.copy()
    out["called_at"] = pd.to_datetime(out["called_at"], utc=True)
    return out[out["status"] != "ok"].sort_values("called_at", ascending=False)
