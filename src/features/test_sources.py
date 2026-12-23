"""Focused checks for source normalization."""
from unittest.mock import patch

import pandas as pd

from src.features.sources import _aqicn
from src.features.store import prepare


def test_aqicn_dash_is_missing():
    response = {
        "data": {
            "time": {"iso": "2026-12-23T19:00:00Z"},
            "aqi": "-",
            "iaqi": {"pm25": {"v": "218"}},
        }
    }
    with patch("src.features.sources._get", return_value=response):
        df = _aqicn("A540730", "aq_lhr")

    prepared = prepare(df)
    assert pd.isna(prepared.loc[0, "aq_lhr_aqi"])
    assert prepared.loc[0, "aq_lhr_pm25_aqi"] == 218.0
