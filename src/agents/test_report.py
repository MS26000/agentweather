"""Deterministic checks for report generation and template fallback."""
from unittest.mock import patch

import pandas as pd

from src.agents.llm import CallLog
from src.agents.report import template_report, write_report
from src.agents.rules import evaluate


def forecast():
    return {
        "aqi": 320.0, "temp_c": 8.0, "humidity": 96.0,
        "uv_index": 1.0, "precip_mm": 0.0, "rain_prob": 0.0,
        "wind_kmh": 2.0, "wind_dir": 45.0,
    }


def test_template_report_contains_forecast_facts():
    fc = forecast()
    target = pd.Timestamp("2026-12-26T10:00:00Z")
    report = template_report(fc, target.tz_convert("Asia/Karachi"), evaluate(fc))

    assert "Lahore" in report["headline"]
    assert "320" in report["body"]
    assert "96%" in report["body"]


def test_write_report_falls_back_to_template():
    fc = forecast()
    target = pd.Timestamp("2026-12-26T10:00:00Z")
    log = CallLog()
    with patch("src.agents.report.get_models", return_value=[]):
        report, source = write_report(fc, target, evaluate(fc), log, key="test")

    assert source == "template"
    assert report["headline"]
    assert report["body"]
    assert log.frame().empty
