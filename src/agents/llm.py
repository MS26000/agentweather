"""LLM access for the agents: Groq over plain HTTP, fallbacks, validation, call log."""
import json
import os
import re
import time
import uuid
from datetime import datetime, timezone

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()
GROQ = "https://api.groq.com/openai/v1"
PREFERRED = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]  # last-resort names
PREFER = ["llama-3.3", "llama-3.1", "gpt-oss-120b", "gpt-oss-20b", "qwen", "minimax"]
SKIP = ("whisper", "guard", "tts", "playai", "orpheus", "safeguard")
NUM = re.compile(r"\d+(?:\.\d+)?")
SYSTEM = ("You write short public weather alerts for Lahore, Pakistan, in calm, plain "
          "language. Do not add facts, numbers or medical claims that are not in the "
          "input. Reply with JSON only.")


class CallLog:
    COLUMNS = ["call_id", "called_at", "agent", "purpose", "model", "attempt",
               "prompt", "response", "latency_ms", "status", "error"]

    def __init__(self):
        self.rows = []

    def add(self, **kw):
        self.rows.append({"call_id": uuid.uuid4().hex,
                          "called_at": datetime.now(timezone.utc).isoformat(), **kw})

    def mark_last_invalid(self, reason):
        self.rows[-1]["status"], self.rows[-1]["error"] = "invalid", reason

    def frame(self):
        return pd.DataFrame(self.rows, columns=self.COLUMNS)


_MODELS = None


def get_models(key):
    """Preferred models that exist for this key; falls back to the preferred names."""
    global _MODELS
    if _MODELS is None:
        try:
            r = requests.get(f"{GROQ}/models", headers={"Authorization": f"Bearer {key}"},
                             timeout=20)
            r.raise_for_status()
            ids = [m["id"] for m in r.json()["data"]]
            usable = [m for m in ids if not any(s in m for s in SKIP)]
            chosen = []
            for want in PREFER:
                chosen += [m for m in usable if want in m and m not in chosen]
            _MODELS = (chosen or usable)[:2] or list(PREFERRED)

        except Exception:
            _MODELS = list(PREFERRED)
    return _MODELS


def chat(prompt, model, key, log, agent, purpose, timeout, attempt, system=SYSTEM):
    t0, status, text, err = time.time(), "ok", None, ""
    payload = {"model": model, "temperature": 0.2, "max_completion_tokens": 1500,
               "messages": [{"role": "system", "content": system},
                            {"role": "user", "content": prompt}]}
    if "gpt-oss" in model:
        payload["reasoning_effort"] = "low"
    try:
        r = requests.post(f"{GROQ}/chat/completions",
                          headers={"Authorization": f"Bearer {key}"},
                          json=payload, timeout=timeout)
    except requests.Timeout:
        status, err = "timeout", "timeout"
    except requests.RequestException as e:
        status, err = "connection_error", type(e).__name__
    else:
        if r.status_code == 429:
            status, err = "rate_limited", r.text[:200]
        elif r.status_code != 200:
            status, err = "http_error", f"HTTP {r.status_code}: {r.text[:200]}"
        else:
            choice = r.json()["choices"][0]
            text = choice["message"].get("content")
            if not text or not text.strip():
                status = "empty"
                err = f"empty response (finish_reason={choice.get('finish_reason')})"
    log.add(agent=agent, purpose=purpose, model=model, attempt=attempt, prompt=prompt,
            response=text or "", latency_ms=int((time.time() - t0) * 1000),
            status=status, error=err)
    return text if status == "ok" else None


def numbers(s):
    return set(NUM.findall(s))


def reword_alert(alert, log, key=None, timeout=20):
    """Return (messages, source). source is 'llm:<model>' or 'template'."""
    key = key or os.getenv("GROQ_API_KEY")
    prompt = (f"Alert: {alert.headline}. Forecast: {alert.detail}.\n"
              "Keep the alert's severity wording exactly (for example say 'unhealthy for "
              "sensitive groups', never just 'unhealthy').\n"
              "Rewrite each message in your own words for residents of Lahore: start with "
              "the key fact, then the advice, at most 30 words each. Keep every number "
              "and all the safety advice:\n"
              f"public: {alert.public}\nsensitive: {alert.sensitive}\n"
              f"workers: {alert.workers}\n"
              'Return JSON only, like {"public": "...", "sensitive": "...", "workers": "..."}')
    allowed = numbers(prompt)
    for attempt, model in enumerate(get_models(key), start=1):
        text = chat(prompt, model, key, log, "alert", f"reword:{alert.rule}", timeout, attempt)
        if text is None:
            continue
        try:
            m = re.search(r"\{.*\}", text, re.S)
            data = json.loads(m.group(0))
            out = {k: str(data[k]).strip() for k in ("public", "sensitive", "workers")}
        except Exception:
            log.mark_last_invalid("not valid JSON with the three messages")
            continue
        if not all(out.values()):
            log.mark_last_invalid("empty message")
            continue
        if not numbers(" ".join(out.values())) <= allowed:
            log.mark_last_invalid("contains a number that was not in the input")
            continue
        return out, f"llm:{model}"
    return {"public": alert.public, "sensitive": alert.sensitive,
            "workers": alert.workers}, "template"