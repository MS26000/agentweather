"""Fit each candidate, save it, load it back, and check the predictions are identical."""
import tempfile
import time
from pathlib import Path

import numpy as np

from src.models.zoo import (LSTMCandidate, SkCandidate, build_training_set,
                            load_candidate, save_candidate)
from src.training.data import metrics

X, Y, base, split, seq = build_training_set()
tr, va = (split == "train").values, (split == "val").values
print("train rows:", int(tr.sum()), "| val rows:", int(va.sum()), "| seq:", seq.shape)

for c in [SkCandidate("ridge", False), SkCandidate("rf", False),
          SkCandidate("rf", True), LSTMCandidate()]:
    t0 = time.time()
    c.fit(X[tr], Y[tr], base[tr], seq[tr])
    p1 = c.predict(X[va], base[va], seq[va])
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "model.joblib"
        save_candidate(c, path)
        size = path.stat().st_size / 1024
        c2 = load_candidate(path)
    p2 = c2.predict(X[va], base[va], seq[va])
    same = bool(np.allclose(p1.values, p2.values, atol=1e-5))
    rmse = metrics(Y.loc[va, "aqi"], p1["aqi"])["rmse"]
    print(f"{c.name:14} | {time.time() - t0:4.0f}s | file {size:7.0f} KB | "
          f"reload identical: {same} | AQI val RMSE {rmse:.2f}")