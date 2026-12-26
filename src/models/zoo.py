"""Deployable candidate models behind one interface: fit(...) and predict(...)."""
import copy
import warnings

import joblib
import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX
from torch import nn

from src.features.load import load_features
from src.training.data import (AQI_SOURCE, RAIN_MM, TARGET_SOURCES, build_dataset,
                               feature_columns)

L = 48
SEQ_COLS = list(dict.fromkeys([
    "temp_c", "humidity", "wind_kmh", "wind_dir_sin", "wind_dir_cos", "uv_index",
    "precip_mm", "om_pm25", "om_pm10", AQI_SOURCE,
    "hour_sin", "hour_cos", "doy_sin", "doy_cos"]))
REG = ["aqi", "temp_c", "humidity", "uv_index", "precip_mm", "wind_kmh",
       "wind_dir_sin", "wind_dir_cos"]
ALL = REG + ["rain_prob"]
LOWER = {"aqi": 0, "uv_index": 0, "precip_mm": 0, "wind_kmh": 0, "humidity": 0,
         "rain_prob": 0}
UPPER = {"humidity": 100, "rain_prob": 1}
SARIMAX_DAYS = 90
SARIMAX_REFIT_DAYS = 7


def clip_targets(p):
    for c in p.columns:
        p[c] = p[c].clip(lower=LOWER.get(c), upper=UPPER.get(c))
    return p


def has_history(df, times):
    pos = pd.Series(np.arange(len(df)), index=df.index)
    return pos.loc[times].values >= L - 1


def make_sequences(df, times):
    """Raw (unstandardised) windows of the last L hours ending at each time."""
    pos = pd.Series(np.arange(len(df)), index=df.index)
    idx = pos.loc[times].values
    vals = df[SEQ_COLS].values.astype("float32")
    windows = sliding_window_view(vals, L, axis=0).transpose(0, 2, 1)
    return np.ascontiguousarray(windows[idx - (L - 1)])


def build_training_set():
    X, Y, base, split = build_dataset()
    df = load_features()
    ok = has_history(df, X.index)
    X, Y, base, split = X[ok], Y[ok], base[ok], split[ok]
    return X, Y, base, split, make_sequences(df, X.index)


class Baseline:
    name = "baseline"

    def fit(self, X, Y, base, seq=None):
        return self

    def predict(self, X, base, seq=None):
        return base[ALL].copy()


class SkCandidate:
    def __init__(self, kind, delta):
        self.kind, self.delta = kind, delta
        self.name = {"ridge": "ridge", "rf": "random_forest"}[kind] + (
            "_delta" if delta else "")

    def _reg(self):
        if self.kind == "ridge":
            return make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        return RandomForestRegressor(n_estimators=100, min_samples_leaf=20,
                                     n_jobs=-1, random_state=42)


    def fit(self, X, Y, base, seq=None):
        self.cols, self.models = list(X.columns), {}
        for t in ALL:
            if t == "rain_prob" and self.kind == "rf":
                m = RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
                                           n_jobs=-1, random_state=42)

                m.fit(X, Y[t].astype(int))
            else:
                y = Y[t] - base[t] if (self.delta and t != "rain_prob") else Y[t]
                m = self._reg().fit(X, y)
            self.models[t] = m
        return self

    def predict(self, X, base, seq=None):
        out = {}
        for t, m in self.models.items():
            Xc = X[self.cols]
            if t == "rain_prob":
                out[t] = (m.predict_proba(Xc)[:, 1] if self.kind == "rf"
                          else np.clip(m.predict(Xc), 0, 1))
            else:
                out[t] = m.predict(Xc) + (base[t].values if self.delta else 0)
        return clip_targets(pd.DataFrame(out, index=X.index))


class _Net(nn.Module):
    def __init__(self, n_in, n_hidden, n_reg):
        super().__init__()
        self.lstm = nn.LSTM(n_in, n_hidden, batch_first=True)
        self.drop = nn.Dropout(0.2)
        self.head = nn.Linear(n_hidden, n_reg + 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(self.drop(out[:, -1]))


class LSTMCandidate:
    name = "lstm"

    def __init__(self, epochs=40, patience=6, seed=42):
        self.epochs, self.patience, self.seed = epochs, patience, seed

    def fit(self, X, Y, base, seq):
        torch.manual_seed(self.seed)
        rng = np.random.RandomState(self.seed)
        n = len(seq)
        cut = int(n * 0.88)  # the last 12% of the rows are only used to stop early
        flat = seq[:cut].reshape(-1, seq.shape[2])
        self.mu, self.sd = flat.mean(axis=0), flat.std(axis=0) + 1e-6
        S = torch.tensor((seq - self.mu) / self.sd, dtype=torch.float32)
        delta = Y[REG] - base[REG]
        self.d_mean = delta.iloc[:cut].mean()
        self.d_std = delta.iloc[:cut].std() + 1e-6
        D = torch.tensor(((delta - self.d_mean) / self.d_std).values, dtype=torch.float32)
        R = torch.tensor(Y["rain_prob"].values, dtype=torch.float32)
        self.net = _Net(seq.shape[2], 64, len(REG))
        mse, bce = nn.MSELoss(), nn.BCEWithLogitsLoss()

        def loss_fn(out, i):
            return mse(out[:, :-1], D[i]) + 0.5 * bce(out[:, -1], R[i])

        opt = torch.optim.Adam(self.net.parameters(), lr=1e-3, weight_decay=1e-5)
        es_i = torch.arange(cut, n)
        best, best_state, bad = float("inf"), None, 0
        for _ in range(self.epochs):
            self.net.train()
            order = rng.permutation(cut)
            for b in range(0, cut, 128):
                i = torch.tensor(order[b:b + 128])
                opt.zero_grad()
                loss_fn(self.net(S[i]), i).backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
            self.net.eval()
            with torch.no_grad():
                val = loss_fn(self.net(S[es_i]), es_i).item()
            if val < best - 1e-4:
                best, best_state, bad = val, copy.deepcopy(self.net.state_dict()), 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        self.net.eval()
        return self

    def predict(self, X, base, seq):
        S = torch.tensor((seq - self.mu) / self.sd, dtype=torch.float32)
        self.net.eval()
        with torch.no_grad():
            out = torch.cat([self.net(S[b:b + 1024])
                             for b in range(0, len(S), 1024)]).numpy()
        pred = pd.DataFrame(
            out[:, :-1] * self.d_std.values + self.d_mean.values + base[REG].values,
            index=X.index, columns=REG)
        pred["rain_prob"] = 1 / (1 + np.exp(-out[:, -1]))
        return clip_targets(pred)


class SARIMAXCandidate:
    name = "sarimax"

    def fit(self, X, Y, base, seq=None):
        self.history = base[ALL].copy()
        self.fit_end = base.index.max()
        self.initial_models = {}
        for target in ALL:
            series = self._series(self.history[target], self.fit_end)
            self.initial_models[target] = self._fit(series, self.fit_end)
        return self

    def _series(self, values, end):
        series = values.copy()
        series.index = series.index.tz_localize(None)
        series = series.asfreq("h")
        return series.loc[end.tz_localize(None) - pd.Timedelta(
            days=SARIMAX_DAYS):end.tz_localize(None)]

    def _fit(self, series, end):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return SARIMAX(series, order=(1, 0, 1),
                           seasonal_order=(0, 1, 1, 24)).fit(disp=False, maxiter=100)

    def predict(self, X, base, seq=None):
        history = pd.concat([self.history, base[ALL]]).sort_index()
        history = history[~history.index.duplicated(keep="last")]
        out = {}
        for target in ALL:
            series = history[target].copy()
            series.index = series.index.tz_localize(None)
            series = series.asfreq("h")
            res = copy.deepcopy(self.initial_models[target])
            last_end = self.fit_end.tz_localize(None)
            last_fit = last_end
            values = []
            for origin in X.index:
                origin = origin.tz_localize(None)
                if origin - last_fit >= pd.Timedelta(days=SARIMAX_REFIT_DAYS):
                    window = series.loc[origin - pd.Timedelta(
                        days=SARIMAX_DAYS):origin]
                    res = self._fit(window, origin)
                    last_end, last_fit = origin, origin
                else:
                    new = series.loc[last_end + pd.Timedelta(hours=1):origin]
                    if len(new):
                        res = res.extend(new)
                        last_end = origin
                values.append(float(res.get_forecast(24).predicted_mean.iloc[-1]))
            out[target] = values
        pred = pd.DataFrame(out, index=X.index)
        return clip_targets(pred)


def save_candidate(c, path):
    joblib.dump(c, path, compress=3)


def load_candidate(path):
    return joblib.load(path)

def inference_set(df, times):
    """Model inputs for the given hours: features, current values, and 48-hour windows."""
    X = df[feature_columns(df)].loc[times]
    if X.isna().any().any():
        raise ValueError("missing feature values at the requested hours")
    base = pd.DataFrame({name: df.loc[times, col] for name, col in TARGET_SOURCES.items()})
    base["rain_prob"] = (df.loc[times, "precip_mm"] > RAIN_MM).astype(float)
    return X, base, make_sequences(df, times)