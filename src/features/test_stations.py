import os

import requests
from dotenv import load_dotenv

load_dotenv()
for ref in ["A540730", "@11765", "@11321"]:
    r = requests.get(
        f"https://api.waqi.info/feed/{ref}/",
        params={"token": os.getenv("AQICN_TOKEN")},
        timeout=30,
    )
    j = r.json()
    if j.get("status") != "ok":
        print(ref, "->", j.get("data"))
        continue
    d = j["data"]
    print(ref, "|", d["city"]["name"], "| aqi:", d["aqi"],
          "| time:", d["time"]["iso"],
          "| pm25:", d["iaqi"].get("pm25", {}).get("v"))