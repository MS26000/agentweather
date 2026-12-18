"""Scores of the naive baseline (repeat the current value) on validation and test."""
import pandas as pd

from src.training.data import build_dataset, metrics, wind_dir_error_deg

X, Y, base, split = build_dataset()
print("feature columns:", X.shape[1])
for part in ("train", "val", "test"):
    m = split == part
    print(f"{part:5} rows: {int(m.sum()):5} | {X.index[m].min()} -> {X.index[m].max()}"
          f" | rainy share: {Y.loc[m, 'rain_prob'].mean() * 100:.1f}%")

rows = []
for part in ("val", "test"):
    m = split == part
    for t in Y.columns:
        rows.append({"split": part, "target": t, **metrics(Y.loc[m, t], base.loc[m, t])})
print()
print(pd.DataFrame(rows).round(3).to_string(index=False))

print()
for part in ("val", "test"):
    m = split == part
    err = wind_dir_error_deg(Y.loc[m, "wind_dir_sin"], Y.loc[m, "wind_dir_cos"],
                             base.loc[m, "wind_dir_sin"], base.loc[m, "wind_dir_cos"])
    print(f"wind direction, naive mean error ({part}): {err:.1f} degrees")