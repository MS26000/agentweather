import os

import requests
from dotenv import load_dotenv

load_dotenv()
# Rectangle around Lahore: south-west lat,lon then north-east lat,lon
BOX = "30.8,73.6,32.2,75.0"

r = requests.get(
    "https://api.waqi.info/map/bounds/",
    params={"token": os.getenv("AQICN_TOKEN"), "latlng": BOX},
    timeout=30,
)
print("status:", r.json().get("status"))
print("raw data (first 200 chars):", str(r.json().get("data"))[:200])
stations = r.json().get("data", [])
print("stations found:", len(stations))
for s in sorted(stations, key=lambda s: s["station"]["time"], reverse=True):
    print(s["uid"], "|", s["station"]["name"], "|",
          s["lat"], s["lon"], "|", s["station"]["time"], "| aqi:", s["aqi"])