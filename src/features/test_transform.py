"""Deterministic checks for feature interpolation and derived features."""
import numpy as np
import pandas as pd

from src.features.transform import CONTINUOUS, add_features, impute


def test_impute_only_short_gaps():
    values = {c: [1.0, 2.0, np.nan, np.nan, 5.0] for c in CONTINUOUS}
    index = pd.date_range("2026-12-25", periods=5, freq="h", tz="UTC")
    df = pd.DataFrame(values, index=index)
    out = impute(df, limit=3)

    assert out.iloc[2:4]["temp_c"].notna().all()
    assert out.iloc[2:4]["temp_c_imputed"].eq(1).all()

    values = {c: [1.0, 2.0, np.nan, np.nan, np.nan, np.nan, 7.0]
              for c in CONTINUOUS}
    index = pd.date_range("2026-12-25", periods=7, freq="h", tz="UTC")
    df = pd.DataFrame(values, index=index)
    out = impute(df, limit=3)
    assert out.iloc[2:6]["temp_c"].isna().all()


def test_add_features_creates_time_and_lag_columns():
    index = pd.date_range("2026-12-25", periods=48, freq="h", tz="UTC")
    df = pd.DataFrame({
        "temp_c": np.linspace(10, 20, len(index)),
        "humidity": np.linspace(40, 80, len(index)),
        "wind_kmh": np.linspace(5, 15, len(index)),
        "uv_index": np.linspace(0, 10, len(index)),
        "precip_mm": np.zeros(len(index)),
        "om_pm25": np.full(len(index), 20.0),
        "om_pm10": np.full(len(index), 40.0),
        "ow_pm25": np.full(len(index), 20.0),
        "ow_pm10": np.full(len(index), 40.0),
    }, index=index)
    out = add_features(df)

    assert "hour_sin" in out
    assert "temp_c_diff1" in out
    assert "aqi_om_rollmax24" in out
    assert "temp_c_lag24" in out
    assert out["temp_c_lag24"].iloc[24] == out["temp_c"].iloc[0]
