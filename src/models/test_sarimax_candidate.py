"""Focused checks for the deployable SARIMAX candidate."""
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.models.zoo import SARIMAXCandidate


class _FakeForecast:
    predicted_mean = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0,
                                7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
                                13.0, 14.0, 15.0, 16.0, 17.0, 18.0,
                                19.0, 20.0, 21.0, 22.0, 23.0, 24.0])


class _FakeResult:
    def extend(self, values):
        return self

    def get_forecast(self, steps):
        return _FakeForecast()


class _FakeSARIMAX:
    def __init__(self, *args, **kwargs):
        pass

    def fit(self, *args, **kwargs):
        return _FakeResult()


def test_sarimax_candidate_prediction_shape():
    idx = pd.date_range("2026-12-25", periods=3, freq="h", tz="UTC")
    X = pd.DataFrame(index=idx)
    base = pd.DataFrame(
        {name: np.arange(3, dtype=float) for name in
         ["aqi", "temp_c", "humidity", "uv_index", "precip_mm", "wind_kmh",
          "wind_dir_sin", "wind_dir_cos", "rain_prob"]},
        index=idx)
    candidate = SARIMAXCandidate()
    with patch("src.models.zoo.SARIMAX", _FakeSARIMAX):
        candidate.fit(X, pd.DataFrame(), base)
        prediction = candidate.predict(X, base)

    assert prediction.index.equals(idx)
    assert list(prediction.columns) == list(base.columns)
    assert prediction["rain_prob"].between(0, 1).all()
