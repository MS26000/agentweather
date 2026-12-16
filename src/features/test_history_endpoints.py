"""Which Open-Meteo history endpoints return our six weather variables?"""
import os

import requests
from dotenv import load_dotenv

load_dotenv()
LAT, LON = os.getenv("LAT"), os.getenv("LON")
VARS = ["temperature_2m", "relative_humidity_2m", "precipitation",
        "uv_index", "wind_speed_10m", "wind_direction_10m"]
SHORT = {"temperature_2m": "temp", "relative_humidity_2m": "hum",
         "precipitation": "rain", "uv_index": "uv",
         "wind_speed_10m": "wind", "wind_direction_10m": "dir"}

TESTS = [
    ("archive", "https://archive-api.open-meteo.com/v1/archive", "2025-12-01", "2025-12-03"),
    ("archive", "https://archive-api.open-meteo.com/v1/archive", "2026-09-01", "2026-09-03"),
    ("historical forecast", "https://historical-forecast-api.open-meteo.com/v1/forecast", "2025-12-01", "2025-12-03"),
    ("historical forecast", "https://historical-forecast-api.open-meteo.com/v1/forecast", "2026-09-01", "2026-09-03"),
    ("forecast, past dates", "https://api.open-meteo.com/v1/forecast", "2026-10-01", "2026-10-03"),
]


def call(url, start, end, variables):
    r = requests.get(url, params={
        "latitude": LAT, "longitude": LON, "timezone": "UTC",
        "start_date": start, "end_date": end,
        "hourly": ",".join(variables)}, timeout=30)
    return r.status_code, r.json()


for name, url, start, end in TESTS:
    code, j = call(url, start, end, VARS)
    note = ""
    if "hourly" not in j:
        print(f"{name:20} {start}: error ({code}): {j.get('reason')}")
        note = " (retried without uv)"
        code, j = call(url, start, end, [v for v in VARS if v != "uv_index"])
        if "hourly" not in j:
            print(f"{name:20} {start}: still error: {j.get('reason')}")
            continue
    h = j["hourly"]
    counts = " ".join(f"{SHORT[v]}={sum(x is not None for x in h.get(v, []))}"
                      for v in VARS)
    print(f"{name:20} {start}: rows={len(h['time'])} | {counts}{note}")