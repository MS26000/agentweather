import os
from datetime import datetime, timezone

import requests
from dotenv import load_dotenv

load_dotenv()
LAT, LON = os.getenv("LAT"), os.getenv("LON")

# US EPA PM2.5 breakpoints (2024 revision): (aqi_lo, aqi_hi, conc_lo, conc_hi)
BP = [(0, 50, 0.0, 9.0), (51, 100, 9.1, 35.4), (101, 150, 35.5, 55.4),
      (151, 200, 55.5, 125.4), (201, 300, 125.5, 225.4), (301, 500, 225.5, 325.4)]


def aqi_to_pm25(aqi):
    for a0, a1, c0, c1 in BP:
        if a0 <= aqi <= a1:
            return c0 + (aqi - a0) * (c1 - c0) / (a1 - a0)


d = requests.get(
    f"https://api.waqi.info/feed/{os.getenv('AQICN_STATION')}/",
    params={"token": os.getenv("AQICN_TOKEN")}, timeout=30,
).json()["data"]
t = datetime.fromisoformat(d["time"]["iso"].replace("Z", "+00:00")).astimezone(timezone.utc)
hour = t.replace(minute=0, second=0, microsecond=0)
print("station time (UTC):", t, "| PM2.5 ~",
      round(aqi_to_pm25(d["iaqi"]["pm25"]["v"]), 1), "ug/m3")

r = requests.get(
    "https://air-quality-api.open-meteo.com/v1/air-quality",
    params={"latitude": LAT, "longitude": LON, "hourly": "pm2_5",
            "start_date": hour.date().isoformat(), "end_date": hour.date().isoformat(),
            "timezone": "UTC"}, timeout=30,
).json()["hourly"]
print("Open-Meteo PM2.5 at that hour:",
      dict(zip(r["time"], r["pm2_5"])).get(hour.strftime("%Y-%m-%dT%H:00")))

ow = requests.get(
    "https://api.openweathermap.org/data/2.5/air_pollution",
    params={"lat": LAT, "lon": LON, "appid": os.getenv("OPENWEATHER_API_KEY")},
    timeout=30,
).json()["list"][0]
print("OpenWeather PM2.5:", ow["components"]["pm2_5"], "| at",
      datetime.fromtimestamp(ow["dt"], timezone.utc))