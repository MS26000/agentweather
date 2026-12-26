"""Focused checks for complete forecast ledger detection."""
import pandas as pd

from src.agents.ledger import latest_complete


class _FeatureGroup:
    def __init__(self, rows):
        self.rows = rows

    def select(self, columns):
        return self

    def read(self, online):
        return self.rows


def test_latest_complete_requires_all_metrics_and_values():
    rows = pd.DataFrame({
        "issue_hour_id": [1] * 8,
        "metric": ["aqi", "temp_c", "humidity", "uv_index",
                   "precip_mm", "rain_prob", "wind_kmh", "wind_dir"],
        "forecast": [100.0, 20.0, 50.0, 5.0, 0.1, 0.2, 10.0, 180.0],
    })
    assert latest_complete(_FeatureGroup(rows), 1)

    rows.loc[2, "forecast"] = float("nan")
    assert not latest_complete(_FeatureGroup(rows), 1)
