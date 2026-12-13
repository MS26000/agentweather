"""Prepare tables for Hopsworks and decide which rows are safe to write."""
import pandas as pd

FG_VERSION = 3
INT_COLS = ("hour_local", "dow", "month")


def prepare(df):
    """Index -> columns, add integer key hour_id, rename timestamp to ts_utc."""
    out = df.copy()
    out["hour_id"] = ((out.index - pd.Timestamp(0, tz="UTC"))
                      // pd.Timedelta(hours=1)).astype("int64")
    out.index.name = "ts_utc"
    out = out.reset_index()
    for c in out.columns:
        if c in ("ts_utc", "hour_id"):
            continue
        if c.endswith("_imputed") or c in INT_COLS:
            out[c] = out[c].astype("int64")
        else:
            out[c] = out[c].astype("float64")
    return out


def get_fg(fs, name, description):
    return fs.get_or_create_feature_group(
        name=name, version=FG_VERSION, description=description,
        primary_key=["hour_id"], event_time="ts_utc",
        online_enabled=True, stream=True,
        time_travel_format="DELTA")
    


def stored_max_hour(fg):
    """Latest hour_id already stored, or None if the group is empty."""
    try:
        ids = fg.select(["hour_id"]).read(online=True)
    except Exception as e:
        print("Could not read stored hours:", type(e).__name__)
        return None
    return int(ids["hour_id"].max()) if len(ids) else None


def new_rows(df, stored_max):
    """First run: only the newest row. Later: only hours newer than stored."""
    if stored_max is None:
        return df.tail(1)
    return df[df["hour_id"] > stored_max]