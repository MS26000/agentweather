import os
from datetime import datetime, timezone

import requests
from dotenv import load_dotenv

load_dotenv()
LAT, LON = os.getenv("LAT"), os.getenv("LON")

print("--- Open-Meteo air quality ---")
for start in ("2022-08-01", "2024-12-01", "2025-12-01", "2026-11-01"):
    r = requests.get(
        "https://air-quality-api.open-meteo.com/v1/air-quality",
        params={"latitude": LAT, "longitude": LON, "hourly": "pm2_5,pm10,us_aqi",
                "start_date": start, "end_date": start, "timezone": "UTC"},
        timeout=30,
    )
    j = r.json()
    if "hourly" in j:
        vals = [v for v in j["hourly"]["us_aqi"] if v is not None]
        print(start, "-> us_aqi rows with data:", len(vals), "of", len(j["hourly"]["time"]))
    else:
        print(start, "-> error:", j.get("reason", r.status_code))

print("--- OpenWeather air pollution history ---")
for start in ("2025-06-01", "2026-06-01"):
    t0 = int(datetime.fromisoformat(start).replace(tzinfo=timezone.utc).timestamp())
    r = requests.get(
        "https://api.openweathermap.org/data/2.5/air_pollution/history",
        params={"lat": LAT, "lon": LON, "start": t0, "end": t0 + 86400,
                "appid": os.getenv("OPENWEATHER_API_KEY")},
        timeout=30,
    )
    print(start, "-> HTTP", r.status_code, "| rows:", len(r.json().get("list", [])))