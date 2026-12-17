"""Are the OpenWeather gaps real, and what do both sources say at the peaks?"""
import os

import pandas as pd
import requests
from dotenv import load_dotenv

from src.features.load import load_features

load_dotenv()
LAT, LON = os.getenv("LAT"), os.getenv("LON")


def ow_pm25(start, end):
    rows = requests.get(
        "https://api.openweathermap.org/data/2.5/air_pollution/history",
        params={"lat": LAT, "lon": LON, "appid": os.getenv("OPENWEATHER_API_KEY"),
                "start": int(pd.Timestamp(start, tz="UTC").timestamp()),
                "end": int(pd.Timestamp(end, tz="UTC").timestamp())},
        timeout=60).json().get("list", [])
    return pd.Series({pd.to_datetime(x["dt"], unit="s", utc=True): x["components"]["pm2_5"]
                      for x in rows})


for label, start, end in [("45h gap, Sep 2026", "2026-09-03", "2026-09-07 06:00"),
                          ("21h gap, Jan 2026", "2026-01-01", "2026-01-03")]:
    s = ow_pm25(start, end)
    if s.empty:
        print(label, "-> API returned no rows")
        continue
    full = pd.date_range(s.index.min(), s.index.max(), freq="h")
    missing = full.difference(s.index)
    print(label, "| rows returned:", len(s), "| hours missing inside range:", len(missing))
    if len(missing):
        print("   first missing:", missing.min(), "| last missing:", missing.max())

df = load_features()
print("\nDec 3 (Open-Meteo peak):")
print(df.loc["2026-12-03 00:00":"2026-12-03 04:00", ["om_pm25", "ow_pm25"]].round(0).to_string())
print("\nJan 20-21 (OpenWeather peak):")
print(df.loc["2026-01-20 22:00":"2026-01-21 04:00", ["om_pm25", "ow_pm25"]].round(0).to_string())