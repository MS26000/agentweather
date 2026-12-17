"""Merge all sources into one hourly table, fuse, impute, add features."""
import numpy as np
import pandas as pd

from src.features.sources import fetch_all

LOCAL_TZ = "Asia/Karachi"

EXPECTED = [
    "om_temp_c", "om_humidity", "om_precip_mm", "om_uv_index", "om_wind_kmh",
    "om_wind_dir_deg", "om_pm25", "om_pm10", "om_us_aqi",
    "ow_temp_c", "ow_humidity", "ow_wind_kmh", "ow_wind_dir_deg",
    "ow_pm25", "ow_pm10", "ow_no2", "ow_o3", "ow_so2", "ow_co",
    "aq_lhr_aqi", "aq_lhr_pm25_aqi", "aq_asr_aqi", "aq_asr_pm25_aqi",
]

# US EPA breakpoints: (aqi_lo, aqi_hi, conc_lo, conc_hi)
PM25_BP = [(0, 50, 0.0, 9.0), (51, 100, 9.1, 35.4), (101, 150, 35.5, 55.4),
           (151, 200, 55.5, 125.4), (201, 300, 125.5, 225.4), (301, 500, 225.5, 325.4)]
PM10_BP = [(0, 50, 0, 54), (51, 100, 55, 154), (101, 150, 155, 254),
           (151, 200, 255, 354), (201, 300, 355, 424), (301, 500, 425, 604)]

CONTINUOUS = ["temp_c", "humidity", "wind_kmh", "uv_index", "wind_dir_sin",
              "wind_dir_cos", "om_pm25", "om_pm10", "ow_pm25", "ow_pm10"]


def _sub_index(conc, bp, decimals):
    if pd.isna(conc):
        return np.nan
    conc = np.floor(conc * 10 ** decimals) / 10 ** decimals  # EPA truncates
    for a0, a1, c0, c1 in bp:
        if c0 <= conc <= c1:
            return round((a1 - a0) / (c1 - c0) * (conc - c0) + a0)
    return 500.0 if conc > bp[-1][3] else np.nan


def us_aqi(pm25, pm10):
    sub = pd.concat([pm25.map(lambda c: _sub_index(c, PM25_BP, 1)),
                     pm10.map(lambda c: _sub_index(c, PM10_BP, 0))], axis=1)
    return sub.max(axis=1, skipna=True)


def merge_sources(frames):
    parts = [df for df in frames.values() if not df.empty]
    df = pd.concat(parts, axis=1).sort_index()
    df = df.reindex(columns=EXPECTED)
    full = pd.date_range(df.index.min(), df.index.max(), freq="h", tz="UTC")
    df = df.reindex(full)
    df.index.name = "timestamp"
    return df


def fuse(raw):
    out = pd.DataFrame(index=raw.index)
    # source priority: Open-Meteo first, OpenWeather as fallback
    out["temp_c"] = raw["om_temp_c"].fillna(raw["ow_temp_c"])
    out["humidity"] = raw["om_humidity"].fillna(raw["ow_humidity"])
    out["wind_kmh"] = raw["om_wind_kmh"].fillna(raw["ow_wind_kmh"])
    wind_dir = raw["om_wind_dir_deg"].fillna(raw["ow_wind_dir_deg"])
    out["wind_dir_sin"] = np.sin(np.deg2rad(wind_dir))
    out["wind_dir_cos"] = np.cos(np.deg2rad(wind_dir))
    # Open-Meteo only
    out["uv_index"] = raw["om_uv_index"]
    out["precip_mm"] = raw["om_precip_mm"]  # never imputed
    # air quality: kept separate per source, never averaged
    for c in ["om_pm25", "om_pm10", "ow_pm25", "ow_pm10"]:
        out[c] = raw[c]
    # other sources kept as separate columns
    for c in ["ow_no2", "ow_o3", "ow_so2", "ow_co", "aq_lhr_aqi",
              "aq_lhr_pm25_aqi", "aq_asr_aqi", "aq_asr_pm25_aqi"]:
        out[c] = raw[c]
    return out


def impute(df, limit=3):
    for c in CONTINUOUS:
        s = df[c]
        missing = s.isna()
        run_id = (missing != missing.shift()).cumsum()
        run_len = missing.groupby(run_id).transform("size")
        fillable = missing & (run_len <= limit)  # only gaps of at most `limit` hours
        interp = s.interpolate(method="time", limit_area="inside")
        df[c] = s.where(~fillable, interp)
        df[f"{c}_imputed"] = (fillable & df[c].notna()).astype(int)
    return df


def add_features(df):
    df["aqi_om"] = us_aqi(df["om_pm25"], df["om_pm10"])
    df["aqi_ow"] = us_aqi(df["ow_pm25"], df["ow_pm10"])

    local = df.index.tz_convert(LOCAL_TZ)
    df["hour_local"] = local.hour
    df["dow"] = local.dayofweek
    df["month"] = local.month
    df["hour_sin"] = np.sin(2 * np.pi * df["hour_local"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour_local"] / 24)
    df["doy_sin"] = np.sin(2 * np.pi * local.dayofyear / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * local.dayofyear / 365.25)

    for c in ["temp_c", "humidity", "aqi_om"]:
        df[f"{c}_diff1"] = df[c].diff(1)
        df[f"{c}_diff3"] = df[c].diff(3)
    for c in ["temp_c", "humidity", "wind_kmh", "aqi_om"]:
        for w in (3, 6, 24):
            df[f"{c}_roll{w}"] = df[c].rolling(w, min_periods=max(1, w // 2)).mean()
    df["aqi_om_rollmax24"] = df["aqi_om"].rolling(24, min_periods=12).max()

    for c in ["temp_c", "humidity", "wind_kmh", "uv_index", "precip_mm", "aqi_om", "aqi_ow"]:
        df[f"{c}_lag24"] = df[c].shift(24)  # also the naive baseline
    return df


def build_features(frames):
    return add_features(impute(fuse(merge_sources(frames))))


if __name__ == "__main__":
    frames, errors = fetch_all()
    df = build_features(frames)
    print("shape:", df.shape, "| failed sources:", errors or "none")
    show = ["temp_c", "humidity", "wind_kmh", "uv_index", "precip_mm",
            "om_pm25", "ow_pm25", "aqi_om", "aqi_ow", "aq_lhr_pm25_aqi"]
    print(df[show].tail(4).round(1).to_string())
    imputed = {c: int(df[c].sum()) for c in df.columns if c.endswith("_imputed")}
    print("imputed values:", {k: v for k, v in imputed.items() if v} or "none")
    nulls = df.isna().sum()
    print("columns with most nulls:", nulls[nulls > 0].sort_values(ascending=False).head(8).to_dict())