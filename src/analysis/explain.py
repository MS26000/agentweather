"""SHAP and permutation explanations for routed forecasting candidates."""
import numpy as np
import pandas as pd
import shap

from src.agents.forecast import latest_complete_hour
from src.features.store import FG_VERSION
from src.models.zoo import (SEQ_COLS, Baseline, LSTMCandidate, SkCandidate,
                            inference_set)
from src.training.data import feature_columns
from src.training.train import load_registered, load_router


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
    df = read_feature_frame(fs)
    issue_time = latest_complete_hour(df)
    times = pd.DatetimeIndex([issue_time])
    X, base, seq = inference_set(df, times)
    background_X = df[feature_columns(df)].dropna().tail(100)

    mr = project.get_model_registry()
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
