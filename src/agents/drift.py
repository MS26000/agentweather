"""Drift Agent measurements: data drift (PSI) and model drift (live error vs validation error)."""
import numpy as np
import pandas as pd
from pyarrow import fs
from pyarrow import fs

from src.agents.forecast import angle_error
from src.features.load import load_features
from src.training.data import AQI_SOURCE, RAIN_MM
from src.training.train import load_router
from src.utils.hops import get_fs

import utils.transport
import utils.session
HORIZON = pd.Timedelta(hours=24)
METRICS = ["aqi", "temp_c", "humidity", "uv_index", "precip_mm", "rain_prob",
           "wind_kmh", "wind_dir"]
RECENT, MIN_RESOLVED = 72, 24
MODEL_DEFAULT = 1.5
MODEL_THRESHOLD = {"precip_mm": 2.5, "rain_prob": 2.5}
LIVE_HOURS, PSI_THRESHOLD = 168, 0.25
SEASON_DAYS = 14
DRIFT_FEATURES = ["temp_c", "humidity", "wind_kmh", "uv_index", "om_pm25", "om_pm10",
                  AQI_SOURCE]


def actual_metrics(df, times):
    """Observed values of the eight metrics at the given hours."""
    d = df.loc[times]
    out = pd.DataFrame(index=times)
    out["aqi"] = d[AQI_SOURCE]
    for c in ["temp_c", "humidity", "uv_index", "precip_mm", "wind_kmh"]:
        out[c] = d[c]
    out["rain_prob"] = (d["precip_mm"] > RAIN_MM).astype(float)
    out["wind_dir"] = np.degrees(np.arctan2(d["wind_dir_sin"], d["wind_dir_cos"])) % 360
    return out


def error_of(metric, forecast, actual):
    """RMSE, or mean angle error in degrees for wind direction."""
    if metric == "wind_dir":
        return float(angle_error(forecast, actual).mean())
    return float(np.sqrt(np.mean((forecast - actual) ** 2)))


def resolve(ledger, df):
    """Ledger rows whose target hour has passed, with the observed value filled in."""
    led = ledger.copy()
    led["issue_time"] = pd.to_datetime(led["issue_time"], utc=True)
    led["target_time"] = pd.to_datetime(led["target_time"], utc=True)
    due = led[led["target_time"] <= df.index.max()].copy()
    act = actual_metrics(df, pd.DatetimeIndex(due["target_time"].unique()))
    due["actual"] = [float(act.at[t, m]) for t, m in zip(due["target_time"], due["metric"])]
    return due


def persistence_reference(df, metric, start):
    """Persistence error on the 30-day validation window used at training time."""
    idx = df.index[(df.index > start) & (df.index <= start + pd.Timedelta(days=30))]
    idx = idx[idx + HORIZON <= df.index.max()]
    now_v = actual_metrics(df, idx)[metric].values
    fut_v = actual_metrics(df, idx + HORIZON)[metric].values
    return error_of(metric, now_v, fut_v)


def model_drift(resolved, router, df):
    rows = []
    start = pd.Timestamp(router["validation_start"])
    for m in METRICS:
        e = router["targets"][m]
        r = resolved[(resolved["metric"] == m) & (resolved["model"] == e["candidate"]) &
                     (resolved["model_version"] == int(e.get("version") or 0))]
        r = r.sort_values("target_time").tail(RECENT)
        row = {"metric": m, "model": e["candidate"], "n": len(r), "recent": np.nan,
               "reference": np.nan, "ratio": np.nan, "threshold": np.nan, "drift": False}
        if len(r) >= MIN_RESOLVED:
            row["recent"] = error_of(m, r["forecast"].values.astype(float),
                                     r["actual"].values.astype(float))
            row["reference"] = e.get("val_score") or persistence_reference(df, m, start)
            row["ratio"] = row["recent"] / row["reference"]
            row["threshold"] = MODEL_THRESHOLD.get(m, MODEL_DEFAULT)
            row["drift"] = bool(row["ratio"] >= row["threshold"])
        rows.append(row)
    return rows


def psi(ref, live, bins=10):
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.clip(np.histogram(ref, edges)[0] / len(ref), 1e-4, None)
    q = np.clip(np.histogram(live, edges)[0] / len(live), 1e-4, None)
    return float(np.sum((q - p) * np.log(q / p)))


def null_psi(ref_values, n_live=LIVE_HOURS, step=24):
    """PSI of 7-day windows inside the reference period against the rest of it."""
    out = []
    for s in range(0, len(ref_values) - n_live + 1, step):
        window = ref_values[s:s + n_live]
        rest = np.concatenate([ref_values[:s], ref_values[s + n_live:]])
        out.append(psi(rest, window))
    return out

def seasonal_reference(df, start, live_end):
    """Training rows within +-14 days of the live window's dates one year earlier."""
    live_start = live_end - pd.Timedelta(hours=LIVE_HOURS)
    lo = live_start - pd.DateOffset(years=1) - pd.Timedelta(days=SEASON_DAYS)
    hi = live_end - pd.DateOffset(years=1) + pd.Timedelta(days=SEASON_DAYS)
    return df[(df.index >= lo) & (df.index <= hi) & (df.index <= start)]


def data_drift(df, router):
    start = pd.Timestamp(router["validation_start"])
    live = df.iloc[-LIVE_HOURS:]
    year_ref = df[df.index <= start]
    season_ref = seasonal_reference(df, start, df.index.max())
    rows = []
    for f in DRIFT_FEATURES:
        ref_vals = season_ref[f].dropna().values
        enough = len(ref_vals) >= 100
        p_season = psi(ref_vals, live[f].dropna().values) if enough else np.nan
        noise = null_psi(ref_vals) if enough else []
        thr = max(PSI_THRESHOLD, max(noise)) if noise else PSI_THRESHOLD
        rows.append({"feature": f,
                     "psi_vs_year": psi(year_ref[f].dropna().values, live[f].dropna().values),
                     "psi_vs_season": p_season, "season_rows": len(season_ref),
                     "threshold": thr, "drift": bool(p_season >= thr)})
    return rows


def main():
    df = load_features(refresh=True)
    project, fs = get_fs()
    router = load_router(project.get_model_registry())

    ledger = fs.get_feature_group("forecast_ledger", version=1).read(online=True)
    resolved = resolve(ledger, df)
    print(f"ledger rows: {len(ledger)} | resolved (target hour has passed): {len(resolved)}")
    print("\nMODEL DRIFT: recent error vs reference error (ratio >= threshold = drift)")
    print(pd.DataFrame(model_drift(resolved, router, df)).round(3).to_string(index=False))
    print(f"\nDATA DRIFT: last {LIVE_HOURS} h vs the training period (PSI >= {PSI_THRESHOLD} = drift)")
    start = pd.Timestamp(router["validation_start"])
    season_ref = seasonal_reference(df, start, df.index.max())
    print("\nNOISE FLOOR: PSI of 7-day windows inside the reference season vs the rest of it")
    rows = []
    for f in DRIFT_FEATURES:
        s = null_psi(season_ref[f].dropna().values)
        rows.append({"feature": f, "windows": len(s), "median": np.median(s), "max": np.max(s)})
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(pd.DataFrame(data_drift(df, router)).round(3).to_string(index=False))


if __name__ == "__main__":
    main()