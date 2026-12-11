import os
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()
LAT, LON = os.getenv("LAT"), os.getenv("LON")

end = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
start = end - timedelta(days=7)

# Open-Meteo air quality (UTC)
r = requests.get(
    "https://air-quality-api.open-meteo.com/v1/air-quality",
    params={"latitude": LAT, "longitude": LON, "hourly": "pm2_5,pm10,us_aqi",
            "start_date": start.date().isoformat(), "end_date": end.date().isoformat(),
            "timezone": "UTC"},
    timeout=30,
)
r.raise_for_status()
h = r.json()["hourly"]
om = pd.DataFrame({
    "time": pd.to_datetime(h["time"], utc=True),
    "om_pm25": h["pm2_5"], "om_pm10": h["pm10"], "om_us_aqi": h["us_aqi"],
})

# OpenWeather air pollution history (UTC)
r = requests.get(
    "https://api.openweathermap.org/data/2.5/air_pollution/history",
    params={"lat": LAT, "lon": LON, "start": int(start.timestamp()),
            "end": int(end.timestamp()), "appid": os.getenv("OPENWEATHER_API_KEY")},
    timeout=30,
)
r.raise_for_status()
rows = r.json()["list"]
ow = pd.DataFrame({
    "time": pd.to_datetime([x["dt"] for x in rows], unit="s", utc=True),
    "ow_pm25": [x["components"]["pm2_5"] for x in rows],
    "ow_pm10": [x["components"]["pm10"] for x in rows],
})

df = om.merge(ow, on="time", how="inner").dropna()
print("overlapping hours:", len(df))
print("PM2.5 correlation:", round(df["om_pm25"].corr(df["ow_pm25"]), 3))
print("PM2.5 mean abs difference:", round((df["om_pm25"] - df["ow_pm25"]).abs().mean(), 1), "ug/m3")
print("PM2.5 means -> Open-Meteo:", round(df["om_pm25"].mean(), 1),
      "| OpenWeather:", round(df["ow_pm25"].mean(), 1))
print(df.tail(8).round(1).to_string(index=False))