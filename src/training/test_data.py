"""Deterministic checks for training data construction and metrics."""
import numpy as np
import pandas as pd

from src.training.data import build_dataset, metrics, wind_dir_error_deg


def test_metrics():
    result = metrics([1, 2, 3], [1, 2, 4])
    assert result["rmse"] == np.sqrt(1 / 3)
    assert result["mae"] == 1 / 3
    assert result["r2"] < 1


def test_wind_direction_error():
    assert wind_dir_error_deg([0, 1], [1, 0], [0, 1], [1, 0]) == 0


def test_build_dataset_shifts_targets_24_hours():
    index = pd.date_range("2026-01-01", periods=30, freq="h", tz="UTC")
    values = {
        "aqi_om": np.arange(30, dtype=float),
        "temp_c": np.arange(30, dtype=float) + 10,
        "humidity": np.arange(30, dtype=float) + 40,
        "uv_index": np.arange(30, dtype=float),
        "precip_mm": np.arange(30, dtype=float) / 10,
        "wind_kmh": np.arange(30, dtype=float) + 5,
        "wind_dir_sin": np.zeros(30),
        "wind_dir_cos": np.ones(30),
    }
    df = pd.DataFrame(values, index=index)
    X, Y, base, split = build_dataset(df)

    assert Y.loc[index[0], "aqi"] == df.loc[index[24], "aqi_om"]
    assert base.loc[index[0], "aqi"] == df.loc[index[0], "aqi_om"]
    assert (split == "train").all()
    assert len(X) == 6
