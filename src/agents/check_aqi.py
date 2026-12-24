"""AQI forecasts against what actually happened (observed values are now in the ledger)."""
import pandas as pd

from src.utils.hops import get_fs

_, fs = get_fs()
led = fs.get_feature_group("forecast_ledger", version=1).read(online=True)
a = led[(led["metric"] == "aqi") & led["actual"].notna()].copy()
a["target_time"] = pd.to_datetime(a["target_time"], utc=True)
a = a.sort_values("target_time").tail(36)
a["error"] = a["forecast"] - a["actual"]
print(a[["target_time", "forecast", "persistence", "actual", "error", "model"]]
      .round(1).to_string(index=False))
print("RMSE forecast:", round(float((a["error"] ** 2).mean() ** 0.5), 1),
      "| RMSE persistence:", round(float(((a["persistence"] - a["actual"]) ** 2).mean() ** 0.5), 1))