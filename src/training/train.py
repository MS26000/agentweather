"""Daily training: fit candidates, compare with the model in service, re-route, register."""
import argparse
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.explain import build_explanation_rows, publish_explanations
from src.features.load import load_features
from src.models.zoo import (Baseline, LSTMCandidate, SARIMAXCandidate, SkCandidate,
                            build_training_set, load_candidate, save_candidate)
from src.training.data import wind_dir_error_deg
from src.utils.hops import get_fs

VAL_DAYS = 30
EMBARGO = pd.Timedelta(hours=24)
MARGIN = 0.03  # a challenger must beat the model in service by at least 3%
ROUTER = "aw_router"
TARGETS = ["aqi", "temp_c", "humidity", "uv_index", "precip_mm", "wind_kmh",
           "rain_prob", "wind_dir"]


def score(P, Yv, t):
    """RMSE, or mean angle error in degrees for wind direction (lower is better)."""
    if t == "wind_dir":
        return float(wind_dir_error_deg(Yv["wind_dir_sin"], Yv["wind_dir_cos"],
                                        P["wind_dir_sin"], P["wind_dir_cos"]))
    return float(np.sqrt(np.mean((P[t].values - Yv[t].values) ** 2)))


def latest(mr, name):
    try:
        models = mr.get_models(name)
    except Exception:
        return None
    return max(models, key=lambda m: m.version) if models else None


def find_file(model, filename):
    return next(Path(model.download()).rglob(filename))


def load_router(mr):
    m = latest(mr, ROUTER)
    if m is None:
        return None
    return json.loads(find_file(m, "router.json").read_text())


def load_registered(mr, name, version):
    return load_candidate(find_file(mr.get_model(name, version=version), "candidate.joblib"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--register", action="store_true", help="write to the Model Registry")
    args = ap.parse_args()

    load_features(refresh=True)  # refresh the local copy from the online store
    X, Y, base, split, seq = build_training_set()
    val_start = X.index.max() - pd.Timedelta(days=VAL_DAYS)
    va = X.index > val_start
    tr = X.index <= val_start - EMBARGO
    print(f"rows: {len(X)} | train {int(tr.sum())} (to {X.index[tr].max()}) | "
          f"validation {int(va.sum())} (from {X.index[va].min()})")
    Yv = Y[va]

    preds = {"baseline": Baseline().predict(X[va], base[va])}
    fitted = {}
    for c in [SkCandidate("ridge", False), SkCandidate("rf", False),
              SkCandidate("rf", True), LSTMCandidate(), SARIMAXCandidate()]:
        c.fit(X[tr], Y[tr], base[tr], seq[tr])
        fitted[c.name] = c
        preds[c.name] = c.predict(X[va], base[va], seq[va])
        print("fitted", c.name)
    new_scores = pd.DataFrame({n: {t: score(P, Yv, t) for t in TARGETS}
                               for n, P in preds.items()})
    print("\nvalidation scores (RMSE; wind_dir in degrees)")
    print(new_scores.round(3).to_string())

    project, _ = get_fs()
    mr = project.get_model_registry()
    router = load_router(mr)
    current = {}
    if router:
        cache = {}
        for t, e in router["targets"].items():
            if e["candidate"] == "baseline":
                P = preds["baseline"]
            else:
                key = (e["registry_name"], e["version"])
                if key not in cache:
                    cache[key] = load_registered(mr, *key)
                P = cache[key].predict(X[va], base[va], seq[va])
            current[t] = score(P, Yv, t)

    entries, log = {}, []
    for t in TARGETS:
        base_s = new_scores.loc[t, "baseline"]
        ranked = new_scores.loc[t].drop("baseline").sort_values()
        best, best_s = ranked.index[0], ranked.iloc[0]
        challenger, chal_s = (best, best_s) if best_s < base_s else ("baseline", base_s)
        cur = router["targets"].get(t) if router else None
        if cur is None or chal_s < current[t] * (1 - MARGIN):
            if challenger == "baseline":
                entries[t] = {"candidate": "baseline"}
            else:
                entries[t] = {"candidate": challenger, "registry_name": f"aw_{challenger}",
                              "version": None, "val_score": round(chal_s, 4),
                              "baseline_val_score": round(base_s, 4),
                              "trained_until": str(val_start)}
            note = "first routing" if cur is None else (
                f"replaces {cur['candidate']} ({current[t]:.3f} -> {chal_s:.3f})")
        else:
            entries[t] = cur
            note = f"keep {cur['candidate']} ({current[t]:.3f}; best challenger " \
                   f"{challenger} {chal_s:.3f})"
        log.append((t, entries[t]["candidate"], note))
    print("\ndecisions")
    for t, cand, note in log:
        print(f"  {t:10} -> {cand:20} | {note}")

    pending = sorted({e["candidate"] for e in entries.values()
                      if e["candidate"] != "baseline" and e.get("version") is None})
    changed = router is None or entries != router["targets"]
    if not args.register:
        print("\nDry run: would register", pending or "no new models",
              "| router changed:", changed)
        return

    for name in pending:
        served = {t: e["val_score"] for t, e in entries.items()
                  if e["candidate"] == name and e.get("version") is None}
        with tempfile.TemporaryDirectory() as d:
            save_candidate(fitted[name], Path(d) / "candidate.joblib")
            model = mr.python.create_model(
                f"aw_{name}", metrics={f"{t}_val": float(s) for t, s in served.items()},
                description=f"{name}, trained until {val_start}")
            model.save(d)
        for t in served:
            entries[t]["version"] = int(model.version)
        print(f"registered aw_{name} version {model.version} for {sorted(served)}")
    if changed:
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "router.json").write_text(json.dumps({
                "created": datetime.now(timezone.utc).isoformat(),
                "validation_start": str(val_start), "targets": entries}, indent=2))
            model = mr.python.create_model(ROUTER, metrics={"targets": float(len(entries))},
                                           description="which model serves which target")
            model.save(d)
        print("registered router version", model.version)
    else:
        print("router unchanged")

    explanation_rows = build_explanation_rows(
        entries, fitted, X, Y, base, split, seq, val_start)
    if not explanation_rows.empty:
        try:
            publish_explanations(project.get_feature_store(), explanation_rows)
            print("published", len(explanation_rows), "model explanation rows")
        except Exception as exc:
            print("Could not publish model explanations:",
                  type(exc).__name__, str(exc))


if __name__ == "__main__":
    main()