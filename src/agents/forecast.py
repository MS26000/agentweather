"""Forecast Agent core: load the routed models, forecast 24 hours ahead."""
import numpy as np
import pandas as pd

from src.features.load import load_features
from src.models.zoo import L, SEQ_COLS, inference_set
from src.training.data import feature_columns
from src.training.train import load_registered, load_router
from src.utils.hops import get_fs

HORIZON = pd.Timedelta(hours=24)
METRICS = ["aqi", "temp_c", "humidity", "uv_index", "precip_mm", "rain_prob",
           "wind_kmh", "wind_dir"]


def to_metrics(P):
    out = P[["aqi", "temp_c", "humidity", "uv_index", "precip_mm", "rain_prob",
             "wind_kmh"]].copy()
    out["wind_dir"] = np.degrees(np.arctan2(P["wind_dir_sin"], P["wind_dir_cos"])) % 360
    return out


def load_models(mr, router):
    cache = {}
    for e in router["targets"].values():
        if e["candidate"] != "baseline":
            key = (e["registry_name"], e["version"])
            if key not in cache:
                cache[key] = load_registered(mr, *key)
    return cache


def latest_complete_hour(df):
    """Newest hour with every model feature and a complete 48-hour sequence."""
    complete = df[feature_columns(df)].notna().all(axis=1)
    sequence_ok = df[SEQ_COLS].notna().all(axis=1).rolling(L).min().eq(1)
    complete &= sequence_ok.fillna(False)
    if not complete.any():
        raise ValueError("no feature row has all model inputs")
    return df.index[complete].max()


def latest_issue_hour(df):
    """Newest hour with every model feature available."""
    complete = df[feature_columns(df)].notna().all(axis=1)
    if not complete.any():
        raise ValueError("no feature row has all model inputs")
    return df.index[complete].max()


def forecast(df, times, router, cache):
    """Return (forecast, baseline) tables: one row per issue hour, one column per metric."""
    X, base, seq = inference_set(df, times)
    preds, fc = {}, {}
    for m in METRICS:
        e = router["targets"][m]
        if e["candidate"] == "baseline":
            P = base
        else:
            key = (e["registry_name"], e["version"])
            if key not in preds:
                preds[key] = cache[key].predict(X, base, seq)
            P = preds[key]
        values = to_metrics(P)[m]
        if values.isna().any():
            values = to_metrics(base)[m]
        fc[m] = values
    return pd.DataFrame(fc), to_metrics(base)


def angle_error(a, b):
    return np.abs((a - b + 180) % 360 - 180)


def main():
    df = load_features(refresh=True)
    project, _ = get_fs()
    mr = project.get_model_registry()
    router = load_router(mr)
    cache = load_models(mr, router)

    t_last = latest_complete_hour(df)
    fc, bl = forecast(df, pd.DatetimeIndex([t_last]), router, cache)
    print(f"\nlatest hour: {t_last} -> forecast for {t_last + HORIZON}")
    show = pd.DataFrame({"forecast": fc.iloc[0], "persistence": bl.iloc[0],
                         "model": {m: router['targets'][m]['candidate'] for m in METRICS}})
    print(show.round(2).to_string())

    past = df.index[df.index <= t_last - HORIZON][-48:]
    fc_p, bl_p = forecast(df, past, router, cache)
    _, act_base, _ = inference_set(df, past + HORIZON)
    act = to_metrics(act_base)
    print(f"\nbacktest on the last {len(past)} issue hours whose outcome is known "
          f"({past.min()} -> {past.max()})")
    rows = []
    for m in METRICS:
        err = angle_error if m == "wind_dir" else (lambda a, b: np.abs(a - b))
        rows.append({"metric": m, "model": router["targets"][m]["candidate"],
                     "mae_model": err(fc_p[m].values, act[m].values).mean(),
                     "mae_persistence": err(bl_p[m].values, act[m].values).mean()})
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()