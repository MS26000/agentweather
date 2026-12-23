"""Fetch each source and return an hourly DataFrame indexed by UTC timestamp."""
import os
from datetime import timedelta

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()
LAT, LON = os.getenv("LAT"), os.getenv("LON")
TIMEOUT = 30


def _get(url, params=None):
    r = requests.get(url, params=params, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


def _now_hour():
    return pd.Timestamp.now(tz="UTC").floor("h")


def fetch_open_meteo_weather(past_days=2):
    j = _get("https://api.open-meteo.com/v1/forecast", {
        "latitude": LAT, "longitude": LON, "timezone": "UTC",
        "hourly": "temperature_2m,relative_humidity_2m,precipitation,uv_index,"
                  "wind_speed_10m,wind_direction_10m",
        "past_days": past_days, "forecast_days": 1})
    h = j["hourly"]
    df = pd.DataFrame({
        "timestamp": pd.to_datetime(h["time"], utc=True),
        "om_temp_c": h["temperature_2m"],
        "om_humidity": h["relative_humidity_2m"],
        "om_precip_mm": h["precipitation"],
        "om_uv_index": h["uv_index"],
        "om_wind_kmh": h["wind_speed_10m"],
        "om_wind_dir_deg": h["wind_direction_10m"],
    }).set_index("timestamp")
    return df[df.index <= _now_hour()]  # drop future (forecast) hours


def fetch_open_meteo_air(past_days=2):
    now = _now_hour()
    j = _get("https://air-quality-api.open-meteo.com/v1/air-quality", {
        "latitude": LAT, "longitude": LON, "timezone": "UTC",
        "hourly": "pm2_5,pm10,us_aqi",
        "start_date": (now - timedelta(days=past_days)).date().isoformat(),
        "end_date": now.date().isoformat()})
    h = j["hourly"]
    df = pd.DataFrame({
        "timestamp": pd.to_datetime(h["time"], utc=True),
        "om_pm25": h["pm2_5"], "om_pm10": h["pm10"], "om_us_aqi": h["us_aqi"],
    }).set_index("timestamp")
    return df[df.index <= now]


def fetch_openweather_air(past_hours=48):
    now = _now_hour()
    j = _get("https://api.openweathermap.org/data/2.5/air_pollution/history", {
        "lat": LAT, "lon": LON, "appid": os.getenv("OPENWEATHER_API_KEY"),
        "start": int((now - timedelta(hours=past_hours)).timestamp()),
        "end": int(now.timestamp())})
    rows = j["list"]
    df = pd.DataFrame({
        "timestamp": pd.to_datetime([x["dt"] for x in rows], unit="s", utc=True),
        "ow_pm25": [x["components"]["pm2_5"] for x in rows],
        "ow_pm10": [x["components"]["pm10"] for x in rows],
        "ow_no2": [x["components"]["no2"] for x in rows],
        "ow_o3": [x["components"]["o3"] for x in rows],
        "ow_so2": [x["components"]["so2"] for x in rows],
        "ow_co": [x["components"]["co"] for x in rows],
    })
    df["timestamp"] = df["timestamp"].dt.floor("h")
    return df.drop_duplicates("timestamp").set_index("timestamp")


def fetch_openweather_current():
    j = _get("https://api.openweathermap.org/data/2.5/weather", {
        "lat": LAT, "lon": LON, "units": "metric",
        "appid": os.getenv("OPENWEATHER_API_KEY")})
    ts = pd.to_datetime(j["dt"], unit="s", utc=True).floor("h")
    return pd.DataFrame({
        "ow_temp_c": [j["main"]["temp"]],
        "ow_humidity": [j["main"]["humidity"]],
        "ow_wind_kmh": [j["wind"]["speed"] * 3.6],  # m/s -> km/h
        "ow_wind_dir_deg": [j["wind"].get("deg")],
    }, index=pd.DatetimeIndex([ts], name="timestamp"))


def _number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _aqicn(station, prefix):
    d = _get(f"https://api.waqi.info/feed/{station}/",
             {"token": os.getenv("AQICN_TOKEN")}) ["data"]
    ts = pd.to_datetime(d["time"]["iso"], utc=True).floor("h")
    return pd.DataFrame({
        f"{prefix}_aqi": [_number(d["aqi"])],
        f"{prefix}_pm25_aqi": [_number(d["iaqi"].get("pm25", {}).get("v"))],
    }, index=pd.DatetimeIndex([ts], name="timestamp"))


def fetch_aqicn_lahore():
    return _aqicn(os.getenv("AQICN_STATION"), "aq_lhr")


def fetch_aqicn_regional():
    return _aqicn(os.getenv("AQICN_REGIONAL_STATION"), "aq_asr")


SOURCES = {
    "open_meteo_weather": fetch_open_meteo_weather,
    "open_meteo_air": fetch_open_meteo_air,
    "openweather_air": fetch_openweather_air,
    "openweather_current": fetch_openweather_current,
    "aqicn_lahore": fetch_aqicn_lahore,
    "aqicn_regional": fetch_aqicn_regional,
}


def fetch_all():
    """Return {name: DataFrame}; a failing source gives an empty frame + its error."""
    out, errors = {}, {}
    for name, fn in SOURCES.items():
        try:
            out[name] = fn()
        except Exception as e:  # API downtime must not crash the run
            out[name] = pd.DataFrame()
            errors[name] = type(e).__name__
    return out, errors


if __name__ == "__main__":
    frames, errors = fetch_all()
    for name, df in frames.items():
        if df.empty:
            print(f"{name}: EMPTY ({errors.get(name)})")
        else:
            print(f"{name}: {len(df)} rows | {df.index.min()} -> {df.index.max()} "
                  f"| nulls: {int(df.isna().sum().sum())}")