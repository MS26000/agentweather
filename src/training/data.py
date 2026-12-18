"""Build the supervised dataset: features at time t, targets 24 hours later."""
import numpy as np
import pandas as pd

from src.features.load import load_features

AQI_SOURCE = "aqi_om"  # one-line switch: "aqi_om" or "aqi_ow"
HORIZON = 24
RAIN_MM = 0.1
TRAIN_END = pd.Timestamp("2026-09-30 23:00", tz="UTC")
VAL_END = pd.Timestamp("2026-11-15 23:00", tz="UTC")

TARGET_SOURCES = {  # target name -> column that is shifted 24 hours back
    "aqi": AQI_SOURCE,
    "temp_c": "temp_c",
    "humidity": "humidity",
    "uv_index": "uv_index",
    "precip_mm": "precip_mm",
    "wind_kmh": "wind_kmh",
    "wind_dir_sin": "wind_dir_sin",
    "wind_dir_cos": "wind_dir_cos",
}


def feature_columns(df):
    skip = ("ow_", "aq_", "aqi_ow")  # version 1: Open-Meteo based inputs only
    return [c for c in df.columns
            if not c.startswith(skip) and not c.endswith("_imputed") and c != "hour_id"]


def build_dataset(df=None):
    df = load_features() if df is None else df
    X = df[feature_columns(df)].copy()

    Y = pd.DataFrame(index=df.index)
    base = pd.DataFrame(index=df.index)  # naive baseline = the current value at t
    for name, col in TARGET_SOURCES.items():
        Y[name] = df[col].shift(-HORIZON)
        base[name] = df[col]
    Y["rain_prob"] = (Y["precip_mm"] > RAIN_MM).astype(float).where(Y["precip_mm"].notna())
    base["rain_prob"] = (df["precip_mm"] > RAIN_MM).astype(float)

    ok = X.notna().all(axis=1) & Y.notna().all(axis=1) & base.notna().all(axis=1)
    X, Y, base = X[ok], Y[ok], base[ok]
    split = pd.Series("test", index=X.index)
    split[X.index <= VAL_END] = "val"
    split[X.index <= TRAIN_END] = "train"
    return X, Y, base, split


def metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_pred - y_true
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return {"rmse": float(np.sqrt(np.mean(err ** 2))),
            "mae": float(np.mean(np.abs(err))),
            "r2": float(1 - np.sum(err ** 2) / ss_tot) if ss_tot > 0 else float("nan")}


def wind_dir_error_deg(true_sin, true_cos, pred_sin, pred_cos):
    a = np.arctan2(true_sin, true_cos)
    b = np.arctan2(pred_sin, pred_cos)
    d = np.abs((a - b + np.pi) % (2 * np.pi) - np.pi)
    return float(np.degrees(d).mean())