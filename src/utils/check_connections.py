import os

import requests
from dotenv import load_dotenv

load_dotenv()

LAT, LON = os.getenv("LAT"), os.getenv("LON")


def check_open_meteo():
    r = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={"latitude": LAT, "longitude": LON,
                "hourly": "temperature_2m", "forecast_days": 1},
        timeout=20,
    )
    return r.status_code == 200, f"HTTP {r.status_code}"


def check_openweather():
    r = requests.get(
        "https://api.openweathermap.org/data/2.5/weather",
        params={"lat": LAT, "lon": LON, "appid": os.getenv("OPENWEATHER_API_KEY")},
        timeout=20,
    )
    return r.status_code == 200, f"HTTP {r.status_code}"


def check_aqicn():
    r = requests.get(
        f"https://api.waqi.info/feed/geo:{LAT};{LON}/",
        params={"token": os.getenv("AQICN_TOKEN")},
        timeout=20,
    )
    status = r.json().get("status")
    return status == "ok", f"status={status}"


def check_groq():
    r = requests.get(
        "https://api.groq.com/openai/v1/models",
        headers={"Authorization": f"Bearer {os.getenv('GROQ_API_KEY')}"},
        timeout=20,
    )
    return r.status_code == 200, f"HTTP {r.status_code}"


def check_hopsworks():
    import hopsworks

    project = hopsworks.login(
        host=os.getenv("HOPSWORKS_HOST"),
        project=os.getenv("HOPSWORKS_PROJECT"),
        api_key_value=os.getenv("HOPSWORKS_API_KEY"),
    )
    project.get_feature_store()
    return True, f"project={project.name}"


CHECKS = [
    ("Open-Meteo (no key)", check_open_meteo),
    ("OpenWeather", check_openweather),
    ("AQICN", check_aqicn),
    ("Groq", check_groq),
    ("Hopsworks", check_hopsworks),
]

if __name__ == "__main__":
    for name, fn in CHECKS:
        try:
            ok, detail = fn()
        except Exception as e:  # print only the error type, never keys
            ok, detail = False, type(e).__name__
        print(f"{'PASS' if ok else 'FAIL'}  {name}  ({detail})")