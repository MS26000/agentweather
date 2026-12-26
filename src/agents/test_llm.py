"""Deterministic checks for LLM call logging and template fallback."""
from unittest.mock import patch

from src.agents.llm import CallLog, numbers, reword_alert
from src.agents.rules import evaluate


def test_numbers_extracts_decimal_values():
    assert numbers("AQI 105, 0.1 mm, 100%") == {"105", "0.1", "100"}


def test_reword_alert_falls_back_to_template():
    alert = evaluate({
        "aqi": 157.7, "temp_c": 17.5, "humidity": 68.3,
        "uv_index": 2.3, "precip_mm": .07, "rain_prob": .03,
        "wind_kmh": 4.1,
    })[0]
    log = CallLog()
    with patch("src.agents.llm.get_models", return_value=[]):
        messages, source = reword_alert(alert, log, key="test")

    assert source == "template"
    assert messages == {
        "public": alert.public,
        "sensitive": alert.sensitive,
        "workers": alert.workers,
    }
    assert log.frame().empty
