"""Ridge and Random Forest, one model per target, compared with the naive baseline."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.training.data import build_dataset, metrics, wind_dir_error_deg

X, Y, base, split = build_dataset()
tr, va, te = split == "train", split == "val", split == "test"

preds = {"ridge": {}, "random_forest": {}, "ridge_delta": {}, "rf_delta": {}}
for target in Y.columns:
    y = Y[target]

    ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    ridge.fit(X[tr], y[tr])
    p = ridge.predict(X)
    preds["ridge"][target] = np.clip(p, 0, 1) if target == "rain_prob" else p

    if target == "rain_prob":
        rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
                                    n_jobs=-1, random_state=42)
        rf.fit(X[tr], y[tr].astype(int))
        preds["random_forest"][target] = rf.predict_proba(X)[:, 1]
    else:
        rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=5,
                                   n_jobs=-1, random_state=42)
        rf.fit(X[tr], y[tr])
        preds["random_forest"][target] = rf.predict(X)
    print("trained:", target)
# Variant: predict the change from the naive baseline, then add the baseline back
for target in Y.columns:
    if target == "rain_prob":  # a yes/no label has no meaningful "change"
        preds["ridge_delta"][target] = preds["ridge"][target]
        preds["rf_delta"][target] = preds["random_forest"][target]
        continue
    delta = Y[target] - base[target]
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(X[tr], delta[tr])
    preds["ridge_delta"][target] = ridge.predict(X) + base[target].values
    rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=5,
                               n_jobs=-1, random_state=42).fit(X[tr], delta[tr])
    preds["rf_delta"][target] = rf.predict(X) + base[target].values
print("trained delta variants")

frames = {"baseline": base,
          "ridge": pd.DataFrame(preds["ridge"], index=X.index),
          "random_forest": pd.DataFrame(preds["random_forest"], index=X.index),
          "ridge_delta": pd.DataFrame(preds["ridge_delta"], index=X.index),
          "rf_delta": pd.DataFrame(preds["rf_delta"], index=X.index)}

rows = []
for part, m in (("val", va), ("test", te)):
    for name, P in frames.items():
        for t in Y.columns:
            rows.append({"split": part, "model": name, "target": t,
                         **metrics(Y.loc[m, t], P.loc[m, t])})
res = pd.DataFrame(rows)
Path("reports").mkdir(exist_ok=True)
res.to_csv("reports/metrics_classical.csv", index=False)

order = ["baseline", "ridge", "random_forest", "ridge_delta", "rf_delta"]
for metric in ("rmse", "r2"):
    for part in ("val", "test"):
        tbl = res[res["split"] == part].pivot(index="target", columns="model",
                                              values=metric)[order]
        print(f"\n{metric.upper()} on {part}")
        print(tbl.round(3).to_string())

print("\nwind direction, mean angle error (degrees)")
for part, m in (("val", va), ("test", te)):
    print(part, {n: round(wind_dir_error_deg(
        Y.loc[m, "wind_dir_sin"], Y.loc[m, "wind_dir_cos"],
        P.loc[m, "wind_dir_sin"], P.loc[m, "wind_dir_cos"]), 1) for n, P in frames.items()})

print("\nrain probability, ROC-AUC (0.5 = chance)")
for part, m in (("val", va), ("test", te)):
    if Y.loc[m, "rain_prob"].nunique() == 2:
        print(part, {n: round(roc_auc_score(Y.loc[m, "rain_prob"], P.loc[m, "rain_prob"]), 3)
                     for n, P in frames.items()})

print("\nAQI average error on test (prediction minus truth); negative = under-predicts")
for n, P in frames.items():
    print(n, round((P.loc[te, "aqi"] - Y.loc[te, "aqi"]).mean(), 1))

for n, P in frames.items():
    if n != "baseline":
        P.to_csv(f"reports/{n}_predictions.csv")