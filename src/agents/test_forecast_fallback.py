"""Focused checks for persistence fallback from invalid model output."""
import pandas as pd
from unittest.mock import patch

from src.agents.forecast import forecast


class _Candidate:
    def predict(self, X, base, seq):
        return pd.DataFrame({
            "aqi": [float("nan")], "temp_c": [20.0], "humidity": [50.0],
            "uv_index": [3.0], "precip_mm": [0.0], "rain_prob": [0.0],
            "wind_kmh": [5.0], "wind_dir_sin": [0.0], "wind_dir_cos": [1.0],
        }, index=X.index)


def test_nan_model_output_falls_back_to_persistence():
    index = pd.date_range("2026-12-25", periods=1, freq="h", tz="UTC")
    X = pd.DataFrame(index=index)
    base = pd.DataFrame({
        "aqi": [42.0], "temp_c": [20.0], "humidity": [50.0],
        "uv_index": [3.0], "precip_mm": [0.0], "rain_prob": [0.0],
        "wind_kmh": [5.0], "wind_dir_sin": [0.0], "wind_dir_cos": [1.0],
    }, index=index)
    router = {"targets": {"aqi": {"candidate": "test",
                                  "registry_name": "test", "version": 1}}}
    cache = {("test", 1): _Candidate()}

    with patch("src.agents.forecast.inference_set", return_value=(X, base, None)), \
         patch("src.agents.forecast.METRICS", ["aqi"]):
        result, _ = forecast(X, index, router, cache)
    assert result.loc[index[0], "aqi"] == 42.0
