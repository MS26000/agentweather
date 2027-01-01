"""Focused tests for model explainability."""
import numpy as np
import pandas as pd

from src.analysis.explain import (build_explanation_rows, explain_lstm,
                                  explain_sklearn)
from src.models.zoo import Baseline


def test_shap_ridge_explanation():
    X = pd.DataFrame({"x": [0., 1., 2., 3., 4.],
                      "z": [4., 3., 2., 1., 0.]})
    y = pd.Series([1., 2., 3., 4., 5.])
    from sklearn.linear_model import Ridge
    model = Ridge().fit(X, y)

    values = explain_sklearn(model, X, "aqi", X)
    assert values.shape == (2,)
    assert np.all(values >= 0)


def test_lstm_permutation_impact():
    class MockCandidate:
        def predict(self, X, base, seq):
            return pd.DataFrame({"aqi": seq[:, 0, 0]}, index=X.index)

    X = pd.DataFrame(index=pd.date_range("2026-12-25", periods=1, freq="h", tz="UTC"))
    base = pd.DataFrame({"aqi": [0.]}, index=X.index)
    seq = np.zeros((1, 48, 14))
    seq[:, :, 0] = np.arange(48)
    seq[:, :, 1] = 1.0

    values = explain_lstm(MockCandidate(), "aqi", X, base, seq)
    assert values[0] > values[1]


def test_build_explanation_rows_for_baseline():
    idx = pd.date_range("2026-12-25", periods=2, freq="h", tz="UTC")
    X = pd.DataFrame({"temp_c": [10.0, 11.0]}, index=idx)
    Y = pd.DataFrame(index=idx)
    base = pd.DataFrame({"aqi": [100.0, 101.0]}, index=idx)
    split = pd.Series(["val", "val"], index=idx)
    seq = np.zeros((2, 48, 14))
    entries = {"aqi": {"candidate": "baseline"}}
    rows = build_explanation_rows(
        entries, {"baseline": Baseline()}, X, Y, base, split, seq,
        "2026-12-25")

    assert len(rows) == 1
    assert rows.iloc[0]["metric"] == "aqi"
    assert rows.iloc[0]["feature"] == "persistence"
    assert rows.iloc[0]["method"] == "baseline"
