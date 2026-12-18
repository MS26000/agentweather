"""LSTM (deep learning family): last 48 hours in, all targets 24 hours ahead out."""
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.metrics import roc_auc_score
from torch import nn

from src.features.load import load_features
from src.training.data import AQI_SOURCE, build_dataset, metrics, wind_dir_error_deg

torch.manual_seed(42)
np.random.seed(42)
L = 48

SEQ_COLS = list(dict.fromkeys([
    "temp_c", "humidity", "wind_kmh", "wind_dir_sin", "wind_dir_cos", "uv_index",
    "precip_mm", "om_pm25", "om_pm10", AQI_SOURCE,
    "hour_sin", "hour_cos", "doy_sin", "doy_cos"]))
LOWER = {"aqi": 0, "uv_index": 0, "precip_mm": 0, "wind_kmh": 0, "humidity": 0}
UPPER = {"humidity": 100}

X, Y, base, split = build_dataset()
df = load_features()
pos = pd.Series(np.arange(len(df)), index=df.index)
idx = pos.loc[X.index].values
keep = idx >= L - 1
X, Y, base, split, idx = X[keep], Y[keep], base[keep], split[keep], idx[keep]

vals = df[SEQ_COLS].values.astype("float32")
train_last = idx[(split == "train").values].max()
mu = vals[: train_last + 1].mean(axis=0)
sd = vals[: train_last + 1].std(axis=0) + 1e-6
vals = (vals - mu) / sd
windows = sliding_window_view(vals, L, axis=0).transpose(0, 2, 1)
seqs = np.ascontiguousarray(windows[idx - (L - 1)])
if np.isnan(seqs).any():
    raise SystemExit("NaN in the input sequences: check the feature table first.")
print("sequences:", seqs.shape, "| inputs:", len(SEQ_COLS))

reg = [c for c in Y.columns if c != "rain_prob"]
delta = Y[reg] - base[reg]
tr_mask = (split == "train").values
d_mean, d_std = delta[tr_mask].mean(), delta[tr_mask].std() + 1e-6
S = torch.tensor(seqs)
D = torch.tensor(((delta - d_mean) / d_std).values, dtype=torch.float32)
R = torch.tensor(Y["rain_prob"].values, dtype=torch.float32)


class Net(nn.Module):
    def __init__(self, n_in, n_hidden, n_reg):
        super().__init__()
        self.lstm = nn.LSTM(n_in, n_hidden, batch_first=True)
        self.drop = nn.Dropout(0.2)
        self.head = nn.Linear(n_hidden, n_reg + 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(self.drop(out[:, -1]))


mse, bce = nn.MSELoss(), nn.BCEWithLogitsLoss()


def loss_fn(out, i):
    return mse(out[:, :-1], D[i]) + 0.5 * bce(out[:, -1], R[i])


tr_i = np.where(tr_mask)[0]
va_i = np.where((split == "val").values)[0]
model = Net(len(SEQ_COLS), 64, len(reg))
opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
best_loss, best_state, bad = float("inf"), None, 0

for epoch in range(1, 41):
    model.train()
    order = np.random.permutation(tr_i)
    total = 0.0
    for b in range(0, len(order), 128):
        i = torch.tensor(order[b:b + 128])
        opt.zero_grad()
        loss = loss_fn(model(S[i]), i)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total += loss.item() * len(i)
    model.eval()
    with torch.no_grad():
        vi = torch.tensor(va_i)
        val_loss = loss_fn(model(S[vi]), vi).item()
    print(f"epoch {epoch:2d} | train {total / len(order):.4f} | val {val_loss:.4f}")
    if val_loss < best_loss - 1e-4:
        best_loss, best_state, bad = val_loss, copy.deepcopy(model.state_dict()), 0
    else:
        bad += 1
        if bad >= 6:
            print("early stop, best val loss:", round(best_loss, 4))
            break
model.load_state_dict(best_state)

model.eval()
with torch.no_grad():
    out = torch.cat([model(S[b:b + 1024]) for b in range(0, len(S), 1024)]).numpy()
pred = pd.DataFrame(out[:, :-1] * d_std.values + d_mean.values + base[reg].values,
                    index=X.index, columns=reg)
for c in reg:
    pred[c] = pred[c].clip(lower=LOWER.get(c), upper=UPPER.get(c))
pred["rain_prob"] = 1 / (1 + np.exp(-out[:, -1]))

Path("models").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)
torch.save({"state": model.state_dict(), "seq_cols": SEQ_COLS, "mu": mu, "sd": sd,
            "d_mean": d_mean.to_dict(), "d_std": d_std.to_dict(), "L": L, "reg": reg},
           "models/lstm.pt")
pred.to_csv("reports/lstm_predictions.csv")

va, te = split == "val", split == "test"
rows = []
for part, m in (("val", va), ("test", te)):
    for name, P in (("baseline", base), ("lstm", pred)):
        for t in Y.columns:
            rows.append({"split": part, "model": name, "target": t,
                         **metrics(Y.loc[m, t], P.loc[m, t])})
res = pd.DataFrame(rows)
res.to_csv("reports/metrics_lstm.csv", index=False)

for metric in ("rmse", "r2"):
    for part in ("val", "test"):
        tbl = res[res["split"] == part].pivot(index="target", columns="model",
                                              values=metric)[["baseline", "lstm"]]
        print(f"\n{metric.upper()} on {part}")
        print(tbl.round(3).to_string())

print("\nwind direction, mean angle error (degrees)")
for part, m in (("val", va), ("test", te)):
    print(part, {n: round(wind_dir_error_deg(
        Y.loc[m, "wind_dir_sin"], Y.loc[m, "wind_dir_cos"],
        P.loc[m, "wind_dir_sin"], P.loc[m, "wind_dir_cos"]), 1)
        for n, P in (("baseline", base), ("lstm", pred))})

print("\nrain probability, ROC-AUC (0.5 = chance)")
for part, m in (("val", va), ("test", te)):
    if Y.loc[m, "rain_prob"].nunique() == 2:
        print(part, {n: round(roc_auc_score(Y.loc[m, "rain_prob"], P.loc[m, "rain_prob"]), 3)
                     for n, P in (("baseline", base), ("lstm", pred))})