"""Check the alert rules on synthetic scenarios, then on the latest real forecast."""
from src.agents.rules import evaluate
from src.utils.hops import get_fs


def fc(aqi, temp_c, humidity, uv_index, precip_mm, rain_prob, wind_kmh):
    return dict(aqi=aqi, temp_c=temp_c, humidity=humidity, uv_index=uv_index,
                precip_mm=precip_mm, rain_prob=rain_prob, wind_kmh=wind_kmh)


SCENARIOS = {
    "calm winter day": (fc(120, 15, 70, 2, 0, 0.02, 5), {("aqi", 1)}),
    "smog and fog": (fc(320, 8, 96, 1, 0, 0.0, 2), {("aqi", 3), ("fog", 2)}),
    "heatwave": (fc(150, 44, 40, 10, 0, 0.0, 12), {("heat", 2), ("uv", 2), ("aqi", 1)}),
    "monsoon storm": (fc(60, 30, 90, 1, 18, 0.9, 55), {("rain", 3), ("wind", 2)}),
    "muggy afternoon": (fc(90, 36, 75, 7, 0, 0.1, 10),
                        {("heat", 1), ("heat_stress", 2), ("uv", 1)}),
    "quiet day": (fc(60, 22, 50, 3, 0, 0.0, 8), set()),
}

for name, (forecast, expected) in SCENARIOS.items():
    got = {(a.rule, a.level) for a in evaluate(forecast)}
    print(f"{'PASS' if got == expected else 'FAIL'}  {name:16} got {sorted(got)}"
          + ("" if got == expected else f" | expected {sorted(expected)}"))

_, fs = get_fs()
led = fs.get_feature_group("forecast_ledger", version=1).read(online=True)
latest = led[led["issue_time"] == led["issue_time"].max()]
real = dict(zip(latest["metric"], latest["forecast"]))
print("\nlatest real forecast, issued", latest["issue_time"].max(), "->",
      {k: round(float(v), 2) for k, v in real.items()})
alerts = evaluate(real)
print("alerts:", len(alerts))
for a in alerts:
    print(f"\n[{a.level}] {a.headline} | {a.detail}")
    print("  public:   ", a.public)
    print("  sensitive:", a.sensitive)
    print("  workers:  ", a.workers)