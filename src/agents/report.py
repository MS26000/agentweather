"""Weather Report Agent: a news-style report from the forecast and alerts."""
import json
import os
import re

from src.agents.llm import chat, get_models, numbers

SYSTEM_REPORT = ("You are a weather news writer for Lahore, Pakistan. Write a short, "
                 "readable news-style report using only the facts and figures given, "
                 "exactly as written. Do not add numbers, places or advice that are not "
                 "in the facts. Reply with JSON only.")
COMPASS = ["north", "north-east", "east", "south-east", "south", "south-west", "west",
           "north-west"]


def compass(deg):
    return COMPASS[int((deg + 22.5) // 45) % 8]


def aqi_category(a):
    for top, name in [(50, "good"), (100, "moderate"), (150, "unhealthy for sensitive groups"),
                      (200, "unhealthy"), (300, "very unhealthy")]:
        if a <= top:
            return name
    return "hazardous"


def facts(fc, local, alerts):
    lines = [f"Forecast for {local:%A %d %B}, around {local:%H:%M} Lahore time:",
             f"- temperature {fc['temp_c']:.1f} C",
             f"- humidity {fc['humidity']:.0f}%",
             f"- wind {fc['wind_kmh']:.0f} km/h from the {compass(fc['wind_dir'])}",
             f"- air quality index {fc['aqi']:.0f} ({aqi_category(fc['aqi'])})",
             f"- UV index {fc['uv_index']:.1f}",
             f"- rain probability {fc['rain_prob']:.0%}, {fc['precip_mm']:.1f} mm in the hour"]
    if alerts:
        lines.append("Active alerts:")
        lines += [f"- {a.headline}: {a.detail}" for a in alerts]
    else:
        lines.append("No active alerts.")
    return "\n".join(lines)


def template_report(fc, local, alerts):
    lead = alerts[0].headline.split(" (")[0] if alerts else "Settled weather"
    rain = ("Rain is unlikely." if fc["rain_prob"] < 0.2
            else f"Rain is possible, with a {fc['rain_prob']:.0%} chance.")
    body = (f"Around {local:%H:%M} on {local:%A %d %B}, Lahore can expect "
            f"{fc['temp_c']:.1f} C with {fc['humidity']:.0f}% humidity and a "
            f"{compass(fc['wind_dir'])} wind near {fc['wind_kmh']:.0f} km/h. Air quality is "
            f"forecast at AQI {fc['aqi']:.0f} ({aqi_category(fc['aqi'])}) and the UV index "
            f"is {fc['uv_index']:.1f}. {rain}")
    if alerts:
        body += " Active alerts: " + "; ".join(a.headline for a in alerts) + "."
    return {"headline": f"{lead} for Lahore on {local:%A}", "body": body}


def write_report(fc, target_utc, alerts, log, key=None, timeout=30):
    """Return (report, source). report has 'headline' and 'body'."""
    key = key or os.getenv("GROQ_API_KEY")
    local = target_utc.tz_convert("Asia/Karachi")
    prompt = (facts(fc, local, alerts) + "\n\nWrite a news-style weather report: a headline "
              "of at most 12 words and a body of 3 to 5 sentences (at most 110 words). "
              "Mention every active alert and use its severity wording exactly, also in "
              "the headline. Return JSON only, like "
              '{"headline": "...", "body": "..."}')
    allowed = numbers(prompt)
    for attempt, model in enumerate(get_models(key), start=1):
        text = chat(prompt, model, key, log, "report", "report:daily", timeout, attempt,
                    system=SYSTEM_REPORT)
        if text is None:
            continue
        try:
            data = json.loads(re.search(r"\{.*\}", text, re.S).group(0))
            out = {k: str(data[k]).strip() for k in ("headline", "body")}
        except Exception:
            log.mark_last_invalid("not valid JSON with headline and body")
            continue
        if not all(out.values()):
            log.mark_last_invalid("empty headline or body")
        elif len(out["headline"].split()) > 16 or len(out["body"].split()) > 140:
            log.mark_last_invalid("too long")
        elif not numbers(out["headline"] + " " + out["body"]) <= allowed:
            log.mark_last_invalid("contains a number that was not in the facts")
        else:
            return out, f"llm:{model}"
    return template_report(fc, local, alerts), "template"