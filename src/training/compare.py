"""Compare every model on the same forecast origins and pick the best one per target."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.training.data import build_dataset, metrics, wind_dir_error_deg

X, Y, base, split = build_dataset()
REP = Path("reports")
FILES = {"ridge": "ridge_predictions.csv", "random_forest": "random_forest_predictions.csv",
         "ridge_delta": "ridge_delta_predictions.csv", "rf_delta": "rf_delta_predictions.csv",
         "lstm": "lstm_predictions.csv", "sarimax": "sarimax_refit_predictions.csv"}

models = {"baseline": base}
for name, f in FILES.items():
    p = pd.read_csv(REP / f, index_col=0)
    p.index = pd.to_datetime(p.index, utc=True)
    models[name] = p

origins = models["sarimax"].index.intersection(Y.index)
sp = split.loc[origins].values
parts = {"val": origins[sp == "val"], "test": origins[sp == "test"]}
print("origins -> val:", len(parts["val"]), "| test:", len(parts["test"]))

TARGETS = ["aqi", "temp_c", "humidity", "uv_index", "precip_mm", "wind_kmh",
           "rain_prob", "wind_dir"]


def score(P, idx, t):
    """RMSE, or mean angle error in degrees for wind direction. NaN if not available."""
    if t == "wind_dir":
        if not {"wind_dir_sin", "wind_dir_cos"} <= set(P.columns):
            return np.nan
        return wind_dir_error_deg(Y.loc[idx, "wind_dir_sin"], Y.loc[idx, "wind_dir_cos"],
                                  P.loc[idx, "wind_dir_sin"], P.loc[idx, "wind_dir_cos"])
    if t not in P.columns:
        return np.nan
    return metrics(Y.loc[idx, t], P.loc[idx, t])["rmse"]


tbl = {part: pd.DataFrame({n: {t: score(P, idx, t) for t in TARGETS}
                           for n, P in models.items()})
       for part, idx in parts.items()}
for part in ("val", "test"):
    print(f"\nRMSE on {part} (wind_dir = mean angle error in degrees)")
    print(tbl[part].round(3).to_string())

rows = []
for t in TARGETS:
    v, te = tbl["val"].loc[t], tbl["test"].loc[t]
    better = v[v < v["baseline"]]  # only models that beat the baseline on validation
    best = better.idxmin() if len(better) else "baseline"
    rows.append({"target": t, "selected": best,
                 "val": round(v[best], 3), "val_baseline": round(v["baseline"], 3),
                 "test": round(te[best], 3), "test_baseline": round(te["baseline"], 3),
                 "val_change_%": round((v[best] / v["baseline"] - 1) * 100, 1),
                 "test_change_%": round((te[best] / te["baseline"] - 1) * 100, 1)})
sel = pd.DataFrame(rows)
sel.to_csv(REP / "model_selection.csv", index=False)
print("\nSelected model per target (chosen on validation only):")
print(sel.to_string(index=False))

print("\nrain probability, ROC-AUC on these origins")
for part, idx in parts.items():
    yt = Y.loc[idx, "rain_prob"]
    if yt.nunique() == 2:
        print(part, "| rainy hours:", int(yt.sum()), {
            n: round(roc_auc_score(yt, P.loc[idx, "rain_prob"]), 3)
            for n, P in models.items() if "rain_prob" in P.columns})