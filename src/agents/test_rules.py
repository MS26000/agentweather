"""Deterministic checks for the fixed alert rules."""
import pytest

from src.agents.rules import evaluate


def forecast(aqi, temp_c, humidity, uv_index, precip_mm, rain_prob, wind_kmh):
    return {
        "aqi": aqi, "temp_c": temp_c, "humidity": humidity,
        "uv_index": uv_index, "precip_mm": precip_mm,
        "rain_prob": rain_prob, "wind_kmh": wind_kmh,
    }


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (forecast(120, 15, 70, 2, 0, .02, 5), {("aqi", 1)}),
        (forecast(320, 8, 96, 1, 0, 0, 2), {("aqi", 3), ("fog", 2)}),
        (forecast(150, 44, 40, 10, 0, 0, 12),
         {("heat", 2), ("uv", 2), ("aqi", 1)}),
        (forecast(60, 30, 90, 1, 18, .9, 55),
         {("rain", 3), ("wind", 2)}),
        (forecast(90, 36, 75, 7, 0, .1, 10),
         {("heat", 1), ("heat_stress", 2), ("uv", 1)}),
        (forecast(60, 22, 50, 3, 0, 0, 8), set()),
    ],
)
def test_alert_scenarios(values, expected):
    assert {(a.rule, a.level) for a in evaluate(values)} == expected
