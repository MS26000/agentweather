"""Backfill history into the online store (only hours older than what is stored)."""
import argparse
import os
import time

import pandas as pd
import requests
from dotenv import load_dotenv

from src.features.store import FG_VERSION, prepare
from src.features.transform import add_features, fuse, impute, merge_sources
from src.utils.hops import get_fs

load_dotenv()
LAT, LON = os.getenv("LAT"), os.getenv("LON")
WARMUP_HOURS = 48
HOUR = pd.Timedelta(hours=1)


def _get(url, params):
    r = requests.get(url, params=params, timeout=60)
    r.raise_for_status()
    return r.json()


def chunks(start, end, days):
    s = start
    while s <= end:
        e = min(s + pd.Timedelta(days=days) - HOUR, end)
        yield s, e
        s = e + HOUR


def _join(parts, start, end):
    df = pd.concat(parts).sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df[(df.index >= start) & (df.index <= end)]


def fetch_weather(start, end):
    parts = []
    for s, e in chunks(start, end, 90):
        h = _get("https://historical-forecast-api.open-meteo.com/v1/forecast", {
            "latitude": LAT, "longitude": LON, "timezone": "UTC",
            "start_date": s.date().isoformat(), "end_date": e.date().isoformat(),
            "hourly": "temperature_2m,relative_humidity_2m,precipitation,"
                      "uv_index,wind_speed_10m,wind_direction_10m"})["hourly"]
        parts.append(pd.DataFrame({
            "timestamp": pd.to_datetime(h["time"], utc=True),
            "om_temp_c": h["temperature_2m"],
            "om_humidity": h["relative_humidity_2m"],
            "om_precip_mm": h["precipitation"],
            "om_uv_index": h["uv_index"],
            "om_wind_kmh": h["wind_speed_10m"],
            "om_wind_dir_deg": h["wind_direction_10m"],
        }).set_index("timestamp"))
    return _join(parts, start, end)


def fetch_air_om(start, end):
    parts = []
    for s, e in chunks(start, end, 90):
        h = _get("https://air-quality-api.open-meteo.com/v1/air-quality", {
            "latitude": LAT, "longitude": LON, "timezone": "UTC",
            "start_date": s.date().isoformat(), "end_date": e.date().isoformat(),
            "hourly": "pm2_5,pm10,us_aqi"})["hourly"]
        parts.append(pd.DataFrame({
            "timestamp": pd.to_datetime(h["time"], utc=True),
            "om_pm25": h["pm2_5"], "om_pm10": h["pm10"], "om_us_aqi": h["us_aqi"],
        }).set_index("timestamp"))
    return _join(parts, start, end)


def fetch_air_ow(start, end):
    parts = []
    for s, e in chunks(start, end, 30):
        rows = _get("https://api.openweathermap.org/data/2.5/air_pollution/history", {
            "lat": LAT, "lon": LON, "appid": os.getenv("OPENWEATHER_API_KEY"),
            "start": int(s.timestamp()), "end": int((e + HOUR).timestamp())})["list"]
        if not rows:
            continue
        comp = lambda k: [x["components"][k] for x in rows]
        parts.append(pd.DataFrame({
            "timestamp": pd.to_datetime([x["dt"] for x in rows], unit="s", utc=True).floor("h"),
            "ow_pm25": comp("pm2_5"), "ow_pm10": comp("pm10"),
            "ow_no2": comp("no2"), "ow_o3": comp("o3"),
            "ow_so2": comp("so2"), "ow_co": comp("co"),
        }).set_index("timestamp"))
    return _join(parts, start, end)


def _insert_with_retry(fg, batch, retries=3):
    for attempt in range(1, retries + 1):
        try:
            fg.insert(batch, write_options={"start_offline_materialization": False})
            return
        except Exception as exc:
            if attempt == retries:
                raise
            wait = 5 * attempt
            print(f"  transient insert error ({exc}); retrying in {wait}s...")
            time.sleep(wait)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=365)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--resume", action="store_true",
                    help="Resume an interrupted backfill using raw_observations' min hour_id as start.")
    args = ap.parse_args()

    _, fs = get_fs()
    fg_feat = fs.get_feature_group("weather_features", version=FG_VERSION)
    fg_raw = fs.get_feature_group("raw_observations", version=FG_VERSION)

    feat_ids = set(fg_feat.select(["hour_id"]).read(online=True)["hour_id"].astype(int))
    raw_ids = set(fg_raw.select(["hour_id"]).read(online=True)["hour_id"].astype(int))
    if not feat_ids:
        raise SystemExit("Store is empty: let the hourly job write first.")

    if args.resume:
        start = pd.Timestamp(0, tz="UTC") + min(raw_ids) * HOUR
        end = start + pd.Timedelta(days=args.days) - HOUR
    else:
        first_stored = pd.Timestamp(0, tz="UTC") + min(feat_ids) * HOUR
        end = first_stored - HOUR
        start = end - pd.Timedelta(days=args.days) + HOUR

    fetch_start = start - pd.Timedelta(hours=WARMUP_HOURS)
    print(f"Backfill window: {start} -> {end}")

    frames = {
        "open_meteo_weather": fetch_weather(fetch_start, end),
        "open_meteo_air": fetch_air_om(fetch_start, end),
        "openweather_air": fetch_air_ow(fetch_start, end),
    }
    for name, df in frames.items():
        print(f"  {name}: {len(df)} rows, {df.index.min()} -> {df.index.max()}")

    raw = merge_sources(frames)
    feats = add_features(impute(fuse(raw)))
    raw = raw[(raw.index >= start) & (raw.index <= end)]
    feats = feats[(feats.index >= start) & (feats.index <= end)]

    raw_prep = prepare(raw)
    feats_prep = prepare(feats)
    raw_prep = raw_prep[~raw_prep["hour_id"].isin(raw_ids)]
    feats_prep = feats_prep[~feats_prep["hour_id"].isin(feat_ids)]

    key = ["temp_c", "humidity", "wind_kmh", "uv_index", "precip_mm",
           "om_pm25", "ow_pm25", "aqi_om", "aqi_ow"]
    print(f"missing rows to write -> raw_observations: {len(raw_prep)} | weather_features: {len(feats_prep)}")
    print("nulls in key columns:", feats[key].isna().sum().to_dict())
    imputed = {c: int(feats[c].sum()) for c in feats.columns
               if c.endswith("_imputed") and feats[c].sum()}
    print("imputed values:", imputed or "none")
    print("means -> temp:", round(feats["temp_c"].mean(), 1),
          "| wind:", round(feats["wind_kmh"].mean(), 1),
          "| aqi_om:", round(feats["aqi_om"].mean(), 1),
          "| aqi_ow:", round(feats["aqi_ow"].mean(), 1))

    if not args.write:
        print("Dry run only. Add --write to store these rows.")
        return

    for name, fg, df in (("raw_observations", fg_raw, raw_prep),
                         ("weather_features", fg_feat, feats_prep)):
        if df.empty:
            print(f"{name}: nothing to write (already complete).")
            continue
        for i in range(0, len(df), 500):
            _insert_with_retry(fg, df.iloc[i:i + 500])
            print(f"{name}: wrote rows {i} -> {min(i + 500, len(df))}")
    print("Done.")


if __name__ == "__main__":
    main()