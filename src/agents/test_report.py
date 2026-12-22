"""Write reports for the latest real forecast and a smog scenario; drill the fallback."""
import pandas as pd

from src.agents.llm import CallLog
from src.agents.report import write_report
from src.agents.rules import evaluate
from src.utils.hops import get_fs

_, fs = get_fs()
led = fs.get_feature_group("forecast_ledger", version=1).read(online=True)
latest = led[led["issue_time"] == led["issue_time"].max()]
real = {k: float(v) for k, v in zip(latest["metric"], latest["forecast"])}
t = pd.Timestamp(latest["target_time"].iloc[0])
target = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")

smog = dict(aqi=320.0, temp_c=8.0, humidity=96.0, uv_index=1.0, precip_mm=0.0,
            rain_prob=0.0, wind_kmh=2.0, wind_dir=45.0)
log = CallLog()
for name, fc, kw in [("latest real forecast", real, {}),
                     ("smog and fog scenario", smog, {}),
                     ("bad API key", real, {"key": "invalid-key"})]:
    alerts = evaluate(fc)
    report, source = write_report(fc, target, alerts, log, **kw)
    print(f"\n== {name} | source: {source} | alerts: {[a.headline for a in alerts]}")
    print(report["headline"])
    print(report["body"])

print("\ncall log")
print(log.frame()[["purpose", "model", "attempt", "latency_ms", "status", "error"]]
      .to_string(index=False))