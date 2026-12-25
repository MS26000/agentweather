"""Drift Agent: fill actuals, measure drift, log, alert the team, request retraining."""
import argparse
import uuid

import pandas as pd

from src.agents.drift import data_drift, model_drift, resolve
from src.agents.ledger import LEDGER, LEDGER_VERSION, hour_id
from src.agents.notify import open_issue, request_training
from src.features.load import load_features
from src.training.train import load_router
from src.utils.hops import get_fs

MIN_DATA_FEATURES = 3
COOLDOWN = pd.Timedelta(hours=24)
WRITE = {"start_offline_materialization": False}


def get_log(fs, name, description, keys):
    return fs.get_or_create_feature_group(
        name=name, version=1, description=description, primary_key=keys,
        event_time="event_time", online_enabled=True, stream=True,
        time_travel_format="DELTA")


def last_training_request(fs):
    try:
        log = fs.get_feature_group("drift_log", version=1).read(online=True)
    except Exception:
        return None
    hit = log[log["action"].str.contains("training_requested", na=False)]
    return pd.to_datetime(hit["event_time"], utc=True).max() if len(hit) else None


def run_drift(df, fs, router, write):
    now = pd.Timestamp.now(tz="UTC")
    led_fg = fs.get_feature_group(LEDGER, version=LEDGER_VERSION)
    ledger = led_fg.read(online=True)

    # 1. observed values for forecasts whose target hour has passed
    resolved = resolve(ledger, df)
    pending = ledger[ledger["actual"].isna()][["issue_hour_id", "metric"]]
    upd = resolved.merge(pending, on=["issue_hour_id", "metric"])
    upd["created_at"] = pd.to_datetime(upd["created_at"], utc=True)
    print(f"ledger rows: {len(ledger)} | resolved: {len(resolved)} | "
          f"observed values to fill in: {len(upd)}")

    # 2. measurements
    mrows, drows = model_drift(resolved, router, df), data_drift(df, router)
    metrics = pd.DataFrame(
        [dict(kind="model", name=r["metric"], score=r["ratio"], threshold=r["threshold"],
              drifted=int(r["drift"]), n=r["n"]) for r in mrows] +
        [dict(kind="data", name=r["feature"], score=r["psi_vs_season"],
              threshold=r["threshold"], drifted=int(r["drift"]), n=r["season_rows"])
         for r in drows])
    metrics["event_time"] = now
    metrics["check_hour_id"] = hour_id(now.floor("h"))
    print(metrics[["kind", "name", "score", "threshold", "drifted", "n"]]
          .round(3).to_string(index=False))

    # 3. drift events
    events = [dict(drift_type="model", metric=r["metric"], score=r["ratio"],
                   threshold=r["threshold"]) for r in mrows if r["drift"]]
    hits = [r for r in drows if r["drift"]]
    if len(hits) >= MIN_DATA_FEATURES:
        events += [dict(drift_type="data", metric=r["feature"], score=r["psi_vs_season"],
                        threshold=r["threshold"]) for r in hits]
    action = "none"
    if events:
        last = last_training_request(fs)
        if last is not None and now - last < COOLDOWN:
            action = "suppressed_by_cooldown"
        elif not write:
            action = "dry_run_would_alert_and_request_training"
        else:
            body = "\n".join(f"- {e['drift_type']} drift on {e['metric']}: score "
                             f"{e['score']:.3f} (threshold {e['threshold']:.3f})"
                             for e in events)
            ok_i, code_i = open_issue(f"Drift detected ({now:%Y-%m-%d %H:%M} UTC)", body)
            ok_t, code_t = request_training()
            action = ("alerted_team" if ok_i else f"alert_failed_{code_i}") + "; " + (
                "training_requested" if ok_t else f"training_request_failed_{code_t}")
    print(f"\ndrift events: {len(events)} | action: {action}")
    for e in events:
        print("  ", e)

    # 4. write everything (only in the Actions job)
    if write:
        if len(upd):
            led_fg.insert(upd, write_options=WRITE)
        get_log(fs, "drift_metrics", "Every drift measurement, one row per check and name",
                ["check_hour_id", "kind", "name"]).insert(metrics, write_options=WRITE)
        if events and action != "suppressed_by_cooldown":
            ev = pd.DataFrame(events)
            ev["event_id"] = [uuid.uuid4().hex for _ in range(len(ev))]
            ev["event_time"], ev["action"] = now, action
            get_log(fs, "drift_log", "Drift events with the action taken",
                    ["event_id"]).insert(ev, write_options=WRITE)
        print("written to the Feature Store")
    return {"events": len(events), "action": action, "observed_filled": len(upd)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    df = load_features(refresh=True)
    project, fs = get_fs()
    router = load_router(project.get_model_registry())
    run_drift(df, fs, router, args.write)


if __name__ == "__main__":
    main()