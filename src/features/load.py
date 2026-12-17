"""Load the stored feature table (cached locally as parquet)."""
from pathlib import Path

import pandas as pd

from src.features.store import FG_VERSION
from src.utils.hops import get_fs

CACHE = Path("data/features.parquet")


def load_features(refresh=False):
    if CACHE.exists() and not refresh:
        return pd.read_parquet(CACHE)
    _, fs = get_fs()
    df = fs.get_feature_group("weather_features", version=FG_VERSION).read(online=True)
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
    df = df.sort_values("ts_utc").drop_duplicates("ts_utc").set_index("ts_utc")
    CACHE.parent.mkdir(exist_ok=True)
    df.to_parquet(CACHE)
    return df