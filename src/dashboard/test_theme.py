"""Focused tests for dynamic weather theme selection."""
import pandas as pd

from app import SECTION_ICONS, footer_html, forecast_summary, forecast_value, icon_heading
from src.dashboard.theme import MODES, dynamic_mode, theme_css


def test_dynamic_storm_mode():
    frame = pd.DataFrame({
        "metric": ["rain_prob", "wind_kmh", "temp_c", "precip_mm"],
        "forecast": [0.9, 40.0, 28.0, 5.0],
        "target_time": ["2026-12-26T10:00:00Z"] * 4,
    })
    assert dynamic_mode(frame) == "storm"


def test_dynamic_night_mode():
    frame = pd.DataFrame({
        "metric": ["rain_prob", "wind_kmh", "temp_c", "precip_mm"],
        "forecast": [0.1, 5.0, 20.0, 0.0],
        "target_time": ["2026-12-26T20:00:00Z"] * 4,
    })
    assert dynamic_mode(frame) == "night"


def test_dynamic_rain_and_hot_modes():
    def frame(rain, precip, temp):
        return pd.DataFrame({
            "metric": ["rain_prob", "precip_mm", "temp_c", "wind_kmh"],
            "forecast": [rain, precip, temp, 5.0],
            "target_time": ["2026-12-26T10:00:00Z"] * 4,
        })

    assert dynamic_mode(frame(0.6, 2.0, 25.0)) == "rain"
    assert dynamic_mode(frame(0.1, 0.0, 38.0)) == "hot"


def test_weather_modes_are_automatic():
    assert "dynamic" not in MODES


def test_missing_forecast_value_is_readable():
    assert forecast_value(float("nan"), "humidity", 0) == "N/A"
    assert forecast_value(0.5, "rain_prob") == "50%"


def test_title_card_css_is_high_contrast():
    css = theme_css("clear")
    assert ".weather-title" in css
    assert "rgba(255, 255, 255, .88)" in css


def test_forecast_summary():
    frame = pd.DataFrame({
        "metric": ["aqi", "rain_prob", "temp_c", "wind_kmh"],
        "forecast": [160.0, 0.8, 38.0, 35.0],
    })
    summary = forecast_summary(frame)
    assert summary["AQI"] == "Unhealthy"
    assert summary["Rain"] == "Likely"
    assert summary["Temperature"] == "Hot"
    assert summary["Wind"] == "Strong"


def test_forecast_summary_handles_missing_aqi():
    frame = pd.DataFrame({
        "metric": ["aqi", "rain_prob", "temp_c", "wind_kmh"],
        "forecast": [float("nan"), 0.1, 20.0, 5.0],
    })
    assert forecast_summary(frame)["AQI"] == "N/A"


def test_footer_contains_profile_links():
    footer = footer_html()
    assert "Built by Muhammad Shahzad" in footer
    assert "https://github.com/MS26000" in footer
    assert "https://www.linkedin.com/in/muhammad-shahzad-0467b2276/" in footer
    assert "https://huggingface.co/MS260000" in footer
    assert "mailto:123muhammadshahzad26@gmail.com" in footer
    assert "<svg" in footer
    assert 'aria-label="GitHub"' in footer


def test_section_icons_and_icon_heading():
    assert SECTION_ICONS["Forecast"] == "⌁"
    heading = icon_heading("◎", "Model explanation", "Feature impact")
    assert "◎" in heading
    assert "Model explanation" in heading
    assert "Feature impact" in heading
