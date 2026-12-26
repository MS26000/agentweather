"""AgentWeather Streamlit dashboard."""
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from src.analysis.explain import explain_current_models
from src.dashboard.data import (failed_calls, latest_alerts, latest_drift_metrics,
                                latest_forecast, latest_report, load_data)
from src.dashboard.theme import dynamic_mode, theme_css
from src.utils.hops import get_fs

st.set_page_config(page_title="AgentWeather", page_icon="🌦️", layout="wide")


def configure_secrets():
    """Copy Streamlit secrets to the environment expected by get_fs."""
    for key in ("HOPSWORKS_HOST", "HOPSWORKS_PROJECT", "HOPSWORKS_API_KEY"):
        if os.getenv(key):
            continue
        try:
            os.environ[key] = str(st.secrets[key])
        except (KeyError, FileNotFoundError):
            pass


@st.cache_data(ttl=300, show_spinner=False)
def dashboard_data():
    project, fs = get_fs()
    data, errors = load_data(fs)
    try:
        explanations, explanation_errors = explain_current_models(project, fs)
    except Exception as exc:
        explanations, explanation_errors = {}, {
            "global": f"{type(exc).__name__}: {exc}"}
    return data, errors, explanations, explanation_errors


def metric_label(name):
    return {
        "aqi": "AQI",
        "temp_c": "Temperature (C)",
        "humidity": "Humidity (%)",
        "uv_index": "UV index",
        "precip_mm": "Precipitation (mm)",
        "rain_prob": "Rain probability",
        "wind_kmh": "Wind (km/h)",
        "wind_dir": "Wind direction",
    }.get(name, name)


def weather_icon(mode):
    return {"clear": "☀️", "rain": "🌧️", "storm": "⛈️",
            "hot": "🌤️", "night": "🌙"}.get(mode, "🌦️")


def forecast_value(value, metric, decimals=1):
    if value is None or pd.isna(value):
        return "N/A"
    if metric == "rain_prob":
        return f"{value:.0%}"
    if metric == "wind_dir":
        return f"{value:.0f}°"
    return f"{value:.{decimals}f}"


def apply_weather_theme(frame):
    motion = st.sidebar.toggle("Ambient animation", value=True)
    mode = dynamic_mode(frame)
    st.markdown(theme_css(mode, motion=motion), unsafe_allow_html=True)
    return mode


def show_weather_hero(frame, mode):
    values = frame.set_index("metric")["forecast"].astype(float).to_dict()
    labels = {"clear": "Clear and settled",
              "rain": "Rain in the forecast",
              "storm": "Stormy conditions",
              "hot": "Hot weather",
              "night": "Night forecast"}
    st.markdown(
        f'<div class="weather-hero"><span class="weather-icon">'
        f'{weather_icon(mode)}</span><strong>{labels[mode]}</strong><br>'
        f'{forecast_value(values.get("temp_c"), "temp_c")} C · '
        f'{forecast_value(values.get("humidity"), "humidity", 0)}% humidity · '
        f'{forecast_value(values.get("wind_kmh"), "wind_kmh", 0)} km/h wind</div>',
        unsafe_allow_html=True)


def show_forecast(data):
    frame = latest_forecast(data["forecast"])
    if frame is None:
        st.info("No forecast ledger rows are available.")
        return
    st.subheader("Latest forecast")
    mode = apply_weather_theme(frame)
    show_weather_hero(frame, mode)
    st.caption(f"Issued {frame['issue_time'].iloc[0]} | target "
               f"{frame['target_time'].iloc[0]}")
    table = frame[["metric", "forecast", "persistence", "actual", "model"]].copy()
    table["metric"] = table["metric"].map(metric_label)
    st.dataframe(table, hide_index=True, width="stretch")

    cards = st.columns(4)
    for i, (_, row) in enumerate(frame.iterrows()):
        forecast = row["forecast"]
        persistence = row["persistence"]
        delta = None
        if pd.notna(forecast) and pd.notna(persistence):
            delta = float(forecast) - float(persistence)
        cards[i % 4].metric(
            metric_label(row["metric"]),
            forecast_value(row["forecast"], row["metric"]),
            None if delta is None else f"{delta:+.2f}")


def show_report_alerts(data):
    report = latest_report(data["reports"])
    if report is not None:
        st.subheader(report["headline"])
        st.write(report["body"])
        st.caption(f"{report['source']} | {report['created_at']}")
    else:
        st.info("No report log rows are available.")

    alerts = latest_alerts(data["alerts"])
    if alerts is not None and not alerts.empty:
        st.subheader("Latest active alerts")
        for _, alert in alerts.iterrows():
            with st.expander(f"{alert['headline']} ({alert['source']})"):
                st.write(alert["detail"])
                st.write("**Public:**", alert["msg_public"])
                st.write("**Sensitive groups:**", alert["msg_sensitive"])
                st.write("**Outdoor workers:**", alert["msg_workers"])
    else:
        st.success("No active alerts in the latest forecast.")


def show_activity(data):
    calls = failed_calls(data["calls"])
    st.subheader("Failed agent calls")
    if calls is None or calls.empty:
        st.success("No failed agent calls are available.")
    else:
        st.dataframe(calls[["called_at", "agent", "purpose", "model", "status", "error"]],
                     hide_index=True, width="stretch")

    st.subheader("Recent reports")
    reports = data["reports"]
    if reports is None or reports.empty:
        st.info("No report log rows are available.")
    else:
        st.dataframe(reports.sort_values("created_at", ascending=False).head(20),
                     hide_index=True, width="stretch")


def show_drift(data):
    st.subheader("Latest drift measurements")
    metrics = latest_drift_metrics(data["drift_metrics"])
    if metrics is None:
        st.info("No drift measurements are available.")
    else:
        st.dataframe(metrics, hide_index=True, width="stretch")

    events = data["drift_events"]
    if events is None or events.empty:
        st.success("No drift events are available.")
    else:
        st.subheader("Recent drift events")
        st.dataframe(events.sort_values("event_time", ascending=False).head(30),
                     hide_index=True, width="stretch")


def show_explanations(explanations, errors):
    if errors:
        for metric, error in errors.items():
            st.warning(f"{metric}: {error}")
    if not explanations:
        st.info("No model explanations are available.")
        return
    st.subheader("Model explanation")
    metric = st.selectbox("Metric", sorted(explanations))
    frame = explanations[metric].sort_values("importance", ascending=False)
    method = frame["method"].iloc[0]
    if method == "baseline":
        st.info("The routed candidate is the naive baseline, so there are no model features.")
        return
    st.caption(f"Method: {method}")
    st.bar_chart(frame.set_index("feature")["importance"])
    st.dataframe(frame, hide_index=True, width="stretch")


def show_eda():
    st.subheader("Exploratory data analysis")
    html = Path("reports/eda")
    files = sorted(html.glob("*.html"))
    if not files:
        st.info("No EDA HTML reports have been generated.")
        return
    selected = st.selectbox("EDA report", [f.name for f in files])
    st.iframe(html / selected, width="stretch", height=650)


def main():
    configure_secrets()
    st.markdown(
        '<div class="weather-title"><h1>AgentWeather</h1>'
        '<p>24-hour forecasts, alerts, reports and drift monitoring</p></div>',
        unsafe_allow_html=True)
    try:
        data, errors, explanations, explanation_errors = dashboard_data()
    except Exception as exc:
        st.error(f"Could not connect to Hopsworks: {type(exc).__name__}: {exc}")
        st.stop()

    if errors:
        with st.expander("Data access warnings"):
            for name, error in errors.items():
                st.warning(f"{name}: {error}")

    section = st.pills(
        "Dashboard section",
        ["Forecast", "Report & alerts", "Agent activity", "Drift", "Explanations", "EDA"],
        default="Forecast", label_visibility="collapsed", width="stretch")
    if section == "Forecast":
        show_forecast(data)
    elif section == "Report & alerts":
        show_report_alerts(data)
    elif section == "Agent activity":
        show_activity(data)
    elif section == "Drift":
        show_drift(data)
    elif section == "Explanations":
        show_explanations(explanations, explanation_errors)
    elif section == "EDA":
        show_eda()


if __name__ == "__main__":
    main()
