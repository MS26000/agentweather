"""Forecast Ledger in the Feature Store: one row per forecast issued."""
import pandas as pd

LEDGER = "forecast_ledger"
LEDGER_VERSION = 1
HORIZON = pd.Timedelta(hours=24)


def hour_id(ts):
    return int((ts - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(hours=1))


def get_ledger(fs):
    return fs.get_or_create_feature_group(
        name=LEDGER, version=LEDGER_VERSION,
        description="Every forecast issued: one row per issue hour and metric",
        primary_key=["issue_hour_id", "metric"], event_time="issue_time",
        online_enabled=True, stream=True, time_travel_format="DELTA")


def last_issued(fg):
    """Newest issue hour already in the ledger, or None."""
    try:
        ids = fg.select(["issue_hour_id"]).read(online=True)
    except Exception as e:
        print("Could not read the ledger:", type(e).__name__)
        return None
    return int(ids["issue_hour_id"].max()) if len(ids) else None


def latest_complete(fg, issue_hour_id):
    """Whether the latest issue hour has a forecast for every metric."""
    try:
        rows = fg.select(["issue_hour_id", "metric", "forecast"]).read(online=True)
    except Exception as e:
        print("Could not inspect the ledger:", type(e).__name__)
        return False
    latest = rows[rows["issue_hour_id"] == issue_hour_id]
    if latest.empty:
        return False
    return (latest["forecast"].notna().all()
            and latest["metric"].nunique() == 8)


def ledger_rows(fc, bl, router, created_at):
    rows = []
    for t in fc.index:
        for m in fc.columns:
            e = router["targets"][m]
            rows.append({
                "issue_hour_id": hour_id(t), "metric": m, "issue_time": t,
                "target_time": t + HORIZON, "forecast": float(fc.loc[t, m]),
                "persistence": float(bl.loc[t, m]), "model": e["candidate"],
                "model_version": int(e.get("version") or 0),
                "created_at": created_at, "actual": float("nan")})
    return pd.DataFrame(rows)