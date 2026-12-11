import os

import requests
from dotenv import load_dotenv

load_dotenv()
r = requests.get(
    "https://api.waqi.info/search/",
    params={"token": os.getenv("AQICN_TOKEN"), "keyword": "lahore"},
    timeout=30,
)
for s in r.json()["data"]:
    print(s["uid"], "|", s["station"]["name"], "|", s["station"]["geo"],
          "|", s["time"]["stime"], "| aqi:", s["aqi"])