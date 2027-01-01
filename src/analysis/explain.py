"""SHAP and permutation explanations for routed forecasting candidates."""
import numpy as np
import pandas as pd
import shap

from src.features.store import FG_VERSION
from src.models.zoo import (SEQ_COLS, Baseline, LSTMCandidate, SkCandidate,
                            inference_set)
from src.training.data import feature_columns


EXPLANATION_GROUP = "model_explanations"
EXPLANATION_VERSION = 1


def explain_sklearn(model, X, target, background=None):
    """Mean absolute SHAP values for one sklearn prediction."""
    if target == "rain_prob" and hasattr(model, "predict_proba"):
        predict = lambda values: model.predict_proba(values)[:, 1]
    else:
        predict = model.predict
    background = X if background is None else background
    values = shap.Explainer(predict, background)(X.iloc[:1]).values
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[..., 0]
    return np.abs(values).mean(axis=0)


def explain_lstm(candidate, target, X, base, seq):
    """Local permutation impact for one sequence-model prediction."""
    original = candidate.predict(X, base, seq)[target].iloc[0]
    impacts = []
    rng = np.random.default_rng(42)
    for i in range(seq.shape[2]):
        permuted = seq.copy()
        permuted[:, :, i] = permuted[:, :, i][:, rng.permutation(seq.shape[1])]
        prediction = candidate.predict(X, base, permuted)[target].iloc[0]
        impacts.append(float(abs(prediction - original)))
    return np.asarray(impacts)


def explain_candidate(candidate, target, X, base, seq, background_X=None):
    """Return a feature-impact table for a routed candidate."""
    if isinstance(candidate, Baseline):
        return pd.DataFrame({"feature": ["baseline"], "importance": [0.0],
                             "method": ["baseline"]})

    targets = ["wind_dir_sin", "wind_dir_cos"] if target == "wind_dir" else [target]
    if isinstance(candidate, SkCandidate):
        features = candidate.cols
        Xc = X[features]
        background = (background_X[features] if background_X is not None else Xc)
        combined = np.zeros(len(features))
        for name in targets:
            combined += explain_sklearn(candidate.models[name], Xc, name, background)
        return pd.DataFrame({"feature": features, "importance": combined,
                             "method": "SHAP"})

    if isinstance(candidate, LSTMCandidate):
        combined = np.zeros(len(SEQ_COLS))
        for name in targets:
            combined += explain_lstm(candidate, name, X, base, seq)
        return pd.DataFrame({"feature": SEQ_COLS, "importance": combined,
                             "method": "permutation"})

    raise TypeError(f"unsupported candidate type: {type(candidate).__name__}")


def read_feature_frame(fs):
    """Read and index the weather feature group."""
    df = fs.get_feature_group("weather_features", version=FG_VERSION).read(online=True)
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
    return df.sort_values("ts_utc").drop_duplicates("ts_utc").set_index("ts_utc")


def explain_current_models(project, fs):
    """Explain every routed model for the latest complete forecast hour."""
    from src.agents.forecast import latest_complete_hour
    df = read_feature_frame(fs)
    issue_time = latest_complete_hour(df)
    times = pd.DatetimeIndex([issue_time])
    X, base, seq = inference_set(df, times)
    background_X = df[feature_columns(df)].dropna().tail(100)

    mr = project.get_model_registry()
    from src.training.train import load_registered, load_router
    router = load_router(mr)
    if router is None:
        raise ValueError("no router model is available")

    cache, explanations, errors = {}, {}, {}
    for target, entry in router["targets"].items():
        try:
            if entry["candidate"] == "baseline":
                explanations[target] = explain_candidate(Baseline(), target, X, base, seq)
                continue
            key = (entry["registry_name"], entry["version"])
            if key not in cache:
                cache[key] = load_registered(mr, *key)
            explanations[target] = explain_candidate(
                cache[key], target, X, base, seq, background_X)
        except Exception as exc:
            errors[target] = f"{type(exc).__name__}: {exc}"
    return explanations, errors


def build_explanation_rows(entries, fitted, X, Y, base, split, seq,
                           trained_until):
    """Create compact explanation rows for the selected routed candidates."""
    va = split == "val"
    Xv, basev, seqv = X[va], base[va], seq[va]
    if len(Xv) == 0:
        return pd.DataFrame()

    created_at = pd.Timestamp.now(tz="UTC")
    rows = []
    for target, entry in entries.items():
        candidate_name = entry["candidate"]
        candidate = fitted.get(candidate_name)
        if candidate_name == "baseline" or candidate is None:
            frame = pd.DataFrame({
                "feature": ["persistence"],
                "importance": [0.0],
                "method": ["baseline"],
            })
        else:
            try:
                frame = explain_candidate(
                    candidate, target, Xv.iloc[[-1]], basev.iloc[[-1]],
                    seqv[-1:], Xv)
            except Exception:
                frame = pd.DataFrame({
                    "feature": ["lagged series"],
                    "importance": [0.0],
                    "method": [candidate_name],
                })
        frame = frame.sort_values("importance", ascending=False).head(10).reset_index(
            drop=True)
        for rank, impact in enumerate(frame.itertuples(index=False), start=1):
            rows.append({
                "metric": target,
                "rank": rank,
                "feature": impact.feature,
                "importance": float(impact.importance),
                "method": impact.method,
                "candidate": candidate_name,
                "trained_until": str(trained_until),
                "created_at": created_at,
            })
    return pd.DataFrame(rows)


def publish_explanations(fs, rows):
    """Write compact explanation rows to Hopsworks."""
    if rows is None or rows.empty:
        return None
    fg = fs.get_or_create_feature_group(
        name=EXPLANATION_GROUP,
        version=EXPLANATION_VERSION,
        description="Lightweight model feature explanations for dashboard display",
        primary_key=["trained_until", "metric", "rank"],
        event_time="created_at",
        online_enabled=True,
        stream=True,
        time_travel_format="DELTA")
    fg.insert(rows, write_options={"start_offline_materialization": False})
    return fg
