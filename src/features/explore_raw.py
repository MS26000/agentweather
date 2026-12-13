import json
import os
from pathlib import Path

import requests
from dotenv import load_dotenv

import utils.transport
import utils.session
load_dotenv()
LAT, LON = os.getenv("LAT"), os.getenv("LON")
TZ = os.getenv("TIMEZONE", "Asia/Karachi")
RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)


def save(name, payload):
    (RAW_DIR / f"{name}.json").write_text(json.dumps(payload, indent=2))


def open_meteo_weather():
    r = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": LAT, "longitude": LON, "timezone": TZ,
            "hourly": "temperature_2m,relative_humidity_2m,precipitation,"
                      "precipitation_probability,uv_index,"
                      "wind_speed_10m,wind_direction_10m",
            "past_days": 1, "forecast_days": 1,
        },
        timeout=30,
    )
    r.raise_for_status()
    data = r.json()
    save("open_meteo_weather", data)
    print("OPEN-METEO hourly keys:", list(data["hourly"].keys()))
    print("  units:", data["hourly_units"])
    print("  rows:", len(data["hourly"]["time"]),
          "| first:", data["hourly"]["time"][0],
          "| last:", data["hourly"]["time"][-1])


def openweather_current():
    r = requests.get(
        "https://api.openweathermap.org/data/2.5/weather",
        params={"lat": LAT, "lon": LON, "units": "metric",
                "appid": os.getenv("OPENWEATHER_API_KEY")},
        timeout=30,
    )
    r.raise_for_status()
    data = r.json()
    save("openweather_current", data)
    print("OPENWEATHER current keys:", list(data.keys()))
    print("  main:", data["main"], "| wind:", data["wind"])
    print("  dt (unix, UTC):", data["dt"])


def openweather_air():
    r = requests.get(
        "https://api.openweathermap.org/data/2.5/air_pollution",
        params={"lat": LAT, "lon": LON,
                "appid": os.getenv("OPENWEATHER_API_KEY")},
        timeout=30,
    )
    r.raise_for_status()
    data = r.json()
    save("openweather_air", data)
    print("OPENWEATHER air:", data["list"][0]["main"], data["list"][0]["components"])


def aqicn_feed():
    r = requests.get(
        f"https://api.waqi.info/feed/geo:{LAT};{LON}/",
        params={"token": os.getenv("AQICN_TOKEN")},
        timeout=30,
    )
    r.raise_for_status()
    data = r.json()["data"]
    save("aqicn_feed", data)
    print("AQICN aqi:", data["aqi"], "| station:", data["city"]["name"])
    print("  pollutants:", {k: v["v"] for k, v in data["iaqi"].items()})
    print("  time:", data["time"]["iso"])


if __name__ == "__main__":
    for fn in (open_meteo_weather, openweather_current, openweather_air, aqicn_feed):
        try:
            fn()
        except Exception as e:
            print(f"FAILED {fn.__name__}: {type(e).__name__}")
        print()