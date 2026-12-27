"""One LangGraph graph for the four agents. Their state lives in the Feature Store."""
import argparse
import operator
from typing import Annotated, Any, TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph

from src.agents.forecast import forecast, latest_issue_hour, load_models
from src.agents.ledger import (HORIZON, get_ledger, hour_id, last_issued,
                               latest_complete, ledger_rows)
from src.agents.llm import CallLog, reword_alert
from src.agents.report import write_report
from src.agents.rules import evaluate
from src.agents.run_drift import run_drift
from src.features.load import load_features
from src.training.train import load_router
from src.utils.hops import get_fs

WRITE = {"start_offline_materialization": False}
NEW_ALERT_REPORT_GAP = pd.Timedelta(hours=3)
DAILY_REPORT_GAP = pd.Timedelta(hours=24)
PROMPT_MAX, RESPONSE_MAX = 700, 500
REPORT_BODY_MAX = 400


class State(TypedDict, total=False):
    df: Any
    project: Any
    fs: Any
    router: Any
    log: Any
    write: bool
    force: bool
    issue_time: Any
    target_time: Any
    new_forecast: bool
    forecast: dict
    alerts: list
    alert_rows: list
    new_alert: bool
    report_trigger: str
    report: dict
    drift: dict
    notes: Annotated[list, operator.add]


def log_fg(fs, name, description, keys, event_time):
    return fs.get_or_create_feature_group(
        name=name, version=1, description=description, primary_key=keys,
        event_time=event_time, online_enabled=True, stream=True,
        time_travel_format="DELTA")


def read_log(fs, name):
    try:
        return fs.get_feature_group(name, version=1).read(online=True)
    except Exception:
        return None


def previous_levels(fs, current_hour):
    log = read_log(fs, "alert_log")
    if log is None or log.empty:
        return {}
    log = log[log["issue_hour_id"] < current_hour]
    if log.empty:
        return {}
    last = log[log["issue_hour_id"] == log["issue_hour_id"].max()]
    return {r: int(lv) for r, lv in zip(last["rule"], last["level"]) if r != "none"}


def last_report_time(fs):
    log = read_log(fs, "report_log")
    if log is None or log.empty:
        return None
    return pd.to_datetime(log["created_at"], utc=True).max()


def forecast_agent(state):
    df, fs, router = state["df"], state["fs"], state["router"]
    t_last = latest_issue_hour(df)
    base = {"issue_time": t_last, "target_time": t_last + HORIZON}
    fg = get_ledger(fs)
    done = last_issued(fg)
    complete = latest_complete(fg, hour_id(t_last))
    if done is not None and done >= hour_id(t_last) and complete and not state.get("force"):
        return {**base, "new_forecast": False,
                "notes": [f"forecast: already issued for {t_last}"]}
    cache = load_models(state["project"].get_model_registry(), router)
    fc, bl = forecast(df, pd.DatetimeIndex([t_last]), router, cache)
    if state["write"]:
        fg.insert(ledger_rows(fc, bl, router, pd.Timestamp.now(tz="UTC")),
                  write_options=WRITE)
    return {**base, "new_forecast": True,
            "forecast": {k: float(v) for k, v in fc.iloc[0].items()},
            "notes": [f"forecast: issued for {t_last} -> target {t_last + HORIZON}"]}


def alert_agent(state):
    fs, log = state["fs"], state["log"]
    now = pd.Timestamp.now(tz="UTC")
    issue, target = state["issue_time"], state["target_time"]
    hid = hour_id(issue)
    alerts = evaluate(state["forecast"])
    prev = previous_levels(fs, hid)
    rows, new_alert = [], False
    for a in alerts:
        msgs, source = reword_alert(a, log)
        is_new = a.level > prev.get(a.rule, 0)
        new_alert = new_alert or is_new
        rows.append(dict(
            issue_hour_id=hid, rule=a.rule, issue_time=issue, target_time=target,
            level=a.level, headline=a.headline, detail=a.detail,
            msg_public=msgs["public"], msg_sensitive=msgs["sensitive"],
            msg_workers=msgs["workers"], source=source, is_new=int(is_new),
            created_at=now))
    if not rows:  # always one row per issue hour, so "previous alerts" is well defined
        rows.append(dict(
            issue_hour_id=hid, rule="none", issue_time=issue, target_time=target, level=0,
            headline="No active alerts", detail="", msg_public="", msg_sensitive="",
            msg_workers="", source="rules", is_new=0, created_at=now))
    if state["write"]:
        log_fg(fs, "alert_log", "Alerts per forecast hour, one row per rule",
               ["issue_hour_id", "rule"], "issue_time").insert(
            pd.DataFrame(rows), write_options=WRITE)
    last = last_report_time(fs)
    trigger = ""
    if new_alert and (last is None or now - last >= NEW_ALERT_REPORT_GAP):
        trigger = "new_alert"
    elif last is None or now - last >= DAILY_REPORT_GAP:
        trigger = "daily"
    return {"alerts": alerts, "alert_rows": rows, "new_alert": new_alert,
            "report_trigger": trigger,
            "notes": [f"alert: {len(alerts)} alert(s), new: {new_alert}, "
                      f"report trigger: {trigger or 'none'}"]}


def report_agent(state):
    now = pd.Timestamp.now(tz="UTC")
    rep, source = write_report(state["forecast"], state["target_time"],
                               state["alerts"], state["log"])
    row = prepare_report_row(dict(
        issue_hour_id=hour_id(state["issue_time"]), issue_time=state["issue_time"],
        created_at=now, trigger_reason=state["report_trigger"],
        headline=rep["headline"], body=rep["body"], source=source))
    if state["write"]:
        log_fg(state["fs"], "report_log", "News-style weather reports",
               ["issue_hour_id"], "created_at").insert(
            pd.DataFrame([row]), write_options=WRITE)
    return {"report": rep,
            "notes": [f"report ({state['report_trigger']}, {source}): {rep['headline']}"]}


def prepare_report_row(row):
    """Fit report text to the online report-log schema."""
    body = str(row["body"])
    if len(body) > REPORT_BODY_MAX:
        short = body[:REPORT_BODY_MAX - 3]
        body = short.rsplit(" ", 1)[0] + "..."
    row = row.copy()
    row["body"] = body
    return row


def drift_agent(state):
    out = run_drift(state["df"], state["fs"], state["router"], state["write"])
    return {"drift": out,
            "notes": [f"drift: {out['events']} event(s), action {out['action']}, "
                      f"{out['observed_filled']} observed values filled"]}


def persist(state):
    log = state["log"]
    n = len(log.rows)
    if state["write"] and n:
        fr = prepare_call_log(log.frame())
        log_fg(state["fs"], "agent_call_log", "Every LLM call: prompt, response, latency, status",
               ["call_id"], "called_at").insert(fr, write_options=WRITE)
    failed = sum(1 for r in log.rows if r["status"] != "ok")
    return {"notes": [f"llm calls: {n} ({failed} not ok)"]}


def prepare_call_log(fr):
    """Convert types and fit text fields to the online feature-group schema."""
    fr = fr.copy()
    fr["called_at"] = pd.to_datetime(fr["called_at"], utc=True)
    fr["attempt"] = fr["attempt"].astype("int64")
    fr["latency_ms"] = fr["latency_ms"].astype("int64")
    fr["prompt"] = fr["prompt"].str.slice(0, PROMPT_MAX)
    fr["response"] = fr["response"].str.slice(0, RESPONSE_MAX)
    return fr


def build():
    g = StateGraph(State)
    g.add_node("forecast_agent", forecast_agent)
    g.add_node("alert_agent", alert_agent)
    g.add_node("report_agent", report_agent)
    g.add_node("drift_agent", drift_agent)
    g.add_node("persist", persist)
    g.add_edge(START, "forecast_agent")
    g.add_conditional_edges("forecast_agent",
                            lambda s: "alert" if s.get("new_forecast") else "drift",
                            {"alert": "alert_agent", "drift": "drift_agent"})
    g.add_conditional_edges("alert_agent",
                            lambda s: "report" if s.get("report_trigger") else "drift",
                            {"report": "report_agent", "drift": "drift_agent"})
    g.add_edge("report_agent", "drift_agent")
    g.add_edge("drift_agent", "persist")
    g.add_edge("persist", END)
    return g.compile()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="write to the Feature Store")
    ap.add_argument("--force", action="store_true",
                    help="treat the newest hour as a new forecast (for testing)")
    args = ap.parse_args()
    df = load_features(refresh=True)
    project, fs = get_fs()
    router = load_router(project.get_model_registry())
    final = build().invoke({"df": df, "project": project, "fs": fs, "router": router,
                            "log": CallLog(), "write": args.write, "force": args.force,
                            "notes": []})
    print("\nrun summary")
    for n in final["notes"]:
        print(" -", n)
    for r in final.get("alert_rows", []):
        print(f"\n[{r['level']}] {r['headline']} ({r['source']}, new={bool(r['is_new'])})")
        for k in ("msg_public", "msg_sensitive", "msg_workers"):
            if r[k]:
                safe = r[k].encode("ascii", "replace").decode("ascii")
                print(f"   {k[4:]}: {safe}")
    if final.get("report"):
        print("\nREPORT:", final["report"]["headline"])
        print(final["report"]["body"])


if __name__ == "__main__":
    main()