"""SARIMAX (statistical family): refit every 7 days on the latest 90 days, roll forward in between."""
import time
import warnings
from pathlib import Path

import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.features.load import load_features
from src.training.data import TARGET_SOURCES, build_dataset, metrics, wind_dir_error_deg

warnings.filterwarnings("ignore")
HOUR = pd.Timedelta(hours=1)
FIT_DAYS = 90
STEP = 3  # one forecast origin every 3 hours on validation and test
REFIT_DAYS = 7

X, Y, base, split = build_dataset()
df = load_features()
origins = X.index[split != "train"][::STEP]
origins_naive = origins.tz_localize(None)
train_end = X.index[split == "train"].max().tz_localize(None)
print("origins:", len(origins), "| fit window:", FIT_DAYS, "days | refit every",
      REFIT_DAYS, "days | first fit ends", train_end)

LOWER = {"aqi": 0, "uv_index": 0, "precip_mm": 0, "wind_kmh": 0, "humidity": 0}
UPPER = {"humidity": 100}

preds = pd.DataFrame(index=origins)
for target, col in TARGET_SOURCES.items():
    t0 = time.time()
    s = df[col].copy()
    s.index = s.index.tz_localize(None)
    s = s.asfreq("h")

    def fit_until(end):
        win = s.loc[end - pd.Timedelta(days=FIT_DAYS):end]
        return SARIMAX(win, order=(1, 0, 1),
                       seasonal_order=(0, 1, 1, 24)).fit(disp=False, maxiter=100)

    res, last_end, last_fit, out = fit_until(train_end), train_end, train_end, []
    for o in origins_naive:
        if o - last_fit >= pd.Timedelta(days=REFIT_DAYS):
            res, last_end, last_fit = fit_until(o), o, o  # refit on the latest data
        else:
            new = s.loc[last_end + HOUR:o]
            if len(new):
                res = res.extend(new)  # keep fitted parameters, add new observations
                last_end = o
        out.append(float(res.get_forecast(24).predicted_mean.iloc[-1]))

    preds[target] = pd.Series(out, index=origins).clip(
        lower=LOWER.get(target), upper=UPPER.get(target))
    print(f"{target}: done in {time.time() - t0:.0f}s")

rows = []
for part in ("val", "test"):
    idx = origins[(split.loc[origins] == part).values]
    for name, P in (("baseline", base), ("sarimax", preds)):
        for t in preds.columns:
            rows.append({"split": part, "model": name, "target": t,
                         **metrics(Y.loc[idx, t], P.loc[idx, t])})
out_df = pd.DataFrame(rows)
Path("reports").mkdir(exist_ok=True)
out_df.to_csv("reports/metrics_sarimax_refit.csv", index=False)
preds.to_csv("reports/sarimax_refit_predictions.csv")

for metric in ("rmse", "r2"):
    for part in ("val", "test"):
        tbl = out_df[out_df["split"] == part].pivot(
            index="target", columns="model", values=metric)[["baseline", "sarimax"]]
        print(f"\n{metric.upper()} on {part} (same origins for both models)")
        print(tbl.round(3).to_string())

print("\nwind direction, mean angle error (degrees)")
for part in ("val", "test"):
    idx = origins[(split.loc[origins] == part).values]
    print(part, {n: round(wind_dir_error_deg(
        Y.loc[idx, "wind_dir_sin"], Y.loc[idx, "wind_dir_cos"],
        P.loc[idx, "wind_dir_sin"], P.loc[idx, "wind_dir_cos"]), 1)
        for n, P in (("baseline", base), ("sarimax", preds))})