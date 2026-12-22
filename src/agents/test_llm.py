"""Reword one real alert with the LLM, then drill the failure fallbacks."""
from src.agents.llm import CallLog, get_models, reword_alert
from src.agents.rules import evaluate

forecast = dict(aqi=157.7, temp_c=17.5, humidity=68.3, uv_index=2.3,
                precip_mm=0.07, rain_prob=0.03, wind_kmh=4.1)
alert = evaluate(forecast)[0]
log = CallLog()
import os
print("models in use:", get_models(os.getenv("GROQ_API_KEY")))

for name, kwargs in [("normal", {}), ("bad API key", {"key": "invalid-key"}),
                     ("tiny timeout", {"timeout": 0.001})]:
    out, source = reword_alert(alert, log, **kwargs)
    print(f"\n{name}: source = {source}")
    for k, v in out.items():
        print(f"  {k}: {v}")

print("\ncall log")
print(log.frame()[["purpose", "model", "attempt", "latency_ms", "status", "error"]]
      .to_string(index=False))