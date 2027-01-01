"""AgentWeather Streamlit dashboard."""
import html
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from src.dashboard.data import (drift_health, failed_calls, forecast_timeline,
                                latest_alerts, latest_drift_event,
                                latest_drift_metrics, latest_feature_time,
                                latest_forecast, latest_report, load_data)
from src.dashboard.theme import dynamic_mode, theme_css
from src.utils.hops import get_fs

st.set_page_config(page_title="AgentWeather", page_icon="🌦️", layout="wide")

SECTION_ICONS = {
    "Forecast": "⌁",
    "Report & alerts": "◉",
    "Agent activity": "◫",
    "Drift": "↗",
    "Explanations": "◎",
    "EDA": "▦",
}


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
    return data, errors


@st.cache_data(ttl=300, show_spinner="Loading model explanations...")
def explanation_data():
    # Explanation artifacts are intentionally not downloaded on-demand in the
    # lightweight Streamlit process. Model/routing metadata is loaded instead.
    return {}, {}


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


def footer_html():
    links = [
        ("GitHub", "https://github.com/MS26000", "github"),
        ("LinkedIn", "https://www.linkedin.com/in/muhammad-shahzad-0467b2276/", "linkedin"),
        ("Hugging Face", "https://huggingface.co/MS260000", "huggingface"),
        ("Email", "mailto:123muhammadshahzad26@gmail.com", "email"),
    ]
    icons = {
        "github": '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 .7a11.3 11.3 0 0 0-3.6 22c.6.1.8-.2.8-.5v-2c-3.3.7-4-1.4-4-1.4-.5-1.4-1.3-1.8-1.3-1.8-1.1-.7.1-.7.1-.7 1.2.1 1.8 1.2 1.8 1.2 1.1 1.8 2.8 1.3 3.5 1 .1-.8.4-1.3.7-1.6-2.7-.3-5.5-1.3-5.5-5.9 0-1.3.5-2.4 1.2-3.2-.1-.3-.5-1.6.1-3.2 0 0 1-.3 3.3 1.2a11.4 11.4 0 0 1 6 0c2.3-1.5 3.3-1.2 3.3-1.2.6 1.6.2 2.9.1 3.2.8.8 1.2 1.9 1.2 3.2 0 4.6-2.8 5.6-5.5 5.9.4.4.8 1.1.8 2.2v3.2c0 .3.2.6.8.5A11.3 11.3 0 0 0 12 .7Z"/></svg>',
        "linkedin": '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5.2 7.7H1.7V22h3.5V7.7ZM3.5 2A2.1 2.1 0 1 0 3.5 6.2 2.1 2.1 0 0 0 3.5 2ZM22.3 13.8c0-4.3-2.3-6.3-5.4-6.3-2.5 0-3.6 1.4-4.2 2.3V7.7H9.2V22h3.5v-7.1c0-1.9.4-3.7 2.7-3.7 2.3 0 2.3 2.1 2.3 3.8V22h3.5l1.1-8.2Z"/></svg>',
        "huggingface": '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20Zm-5 7.3a1.2 1.2 0 1 1 0 2.4 1.2 1.2 0 0 1 0-2.4Zm10 0a1.2 1.2 0 1 1 0 2.4 1.2 1.2 0 0 1 0-2.4ZM12 18c-2.4 0-4.4-1.2-5.3-3.1h10.6C16.4 16.8 14.4 18 12 18Zm-3.2-5.5c.6-.8 1.7-1.3 3.2-1.3s2.6.5 3.2 1.3c.2.3.1.7-.2.9-.3.2-.7.1-.9-.2-.4-.5-1.1-.8-2.1-.8s-1.7.3-2.1.8c-.2.3-.6.4-.9.2-.3-.2-.4-.6-.2-.9Z"/></svg>',
        "email": '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 4h18a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2Zm9 9 8-6H4l8 6Zm0 2L4 9v9h16V9l-8 6Z"/></svg>',
    }
    rendered = " ".join(
        f'<a href="{html.escape(url)}" target="_blank" rel="noopener noreferrer" '
        f'aria-label="{html.escape(label)}" title="{html.escape(label)}">'
        f'{icons[icon]}<span>{html.escape(label)}</span></a>'
        for label, url, icon in links)
    return (
        '<div class="app-footer"><strong>Built by Muhammad Shahzad</strong>'
        f'<div class="profile-links">{rendered}</div></div>')


def icon_heading(icon, title, subtitle=None):
    extra = f'<p>{html.escape(subtitle)}</p>' if subtitle else ""
    return (
        f'<div class="icon-heading"><span class="icon-heading-icon">'
        f'{icon}</span><div><h2>{html.escape(title)}</h2>{extra}</div></div>')


def forecast_value(value, metric, decimals=1):
    if value is None or pd.isna(value):
        return "N/A"
    if metric == "rain_prob":
        return f"{value:.0%}"
    if metric == "wind_dir":
        return f"{value:.0f}°"
    return f"{value:.{decimals}f}"


def aqi_category(value):
    if pd.isna(value):
        return "N/A"
    if value <= 50:
        return "Good"
    if value <= 100:
        return "Moderate"
    if value <= 150:
        return "Unhealthy for sensitive groups"
    if value <= 200:
        return "Unhealthy"
    if value <= 300:
        return "Very unhealthy"
    return "Hazardous"


def forecast_summary(frame):
    values = frame.set_index("metric")["forecast"].astype(float).to_dict()
    rain = values.get("rain_prob", 0)
    temp = values.get("temp_c", 20)
    wind = values.get("wind_kmh", 0)
    return {
        "AQI": f"{aqi_category(values.get('aqi', 0))}",
        "Rain": "Likely" if rain >= .5 else "Unlikely",
        "Temperature": "Hot" if temp >= 35 else "Cold" if temp <= 5 else "Comfortable",
        "Wind": "Strong" if wind >= 30 else "Moderate" if wind >= 15 else "Calm",
    }


def show_alert_banner(data):
    alerts = latest_alerts(data["alerts"])
    if alerts is None or alerts.empty:
        st.success("No active alerts in the latest forecast.")
        return
    alert = alerts.sort_values("level", ascending=False).iloc[0]
    level = int(alert["level"])
    label = {1: "Advisory", 2: "Warning", 3: "Severe"}.get(level, "Alert")
    headline = html.escape(str(alert["headline"]))
    st.markdown(
        f'<div class="alert-banner level-{level}"><strong>{label}</strong>'
        f'<span>{headline}</span></div>', unsafe_allow_html=True)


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


def show_freshness(data):
    latest = latest_feature_time(data["features"])
    if latest is None:
        st.warning("Latest feature hour is unavailable.")
        return
    age = pd.Timestamp.now(tz="UTC") - latest
    status = "Fresh" if age <= pd.Timedelta(hours=3) else "Stale"
    st.caption(f"Feature-store status: online | Latest feature hour: {latest} "
               f"| {status} ({age.total_seconds() / 3600:.1f}h old)")


def show_forecast(data):
    frame = latest_forecast(data["forecast"])
    if frame is None:
        st.info("No forecast ledger rows are available.")
        return
    st.markdown(icon_heading("⌁", "Latest forecast",
                             "The newest complete 24-hour forecast"),
                unsafe_allow_html=True)
    mode = dynamic_mode(frame)
    show_weather_hero(frame, mode)
    show_alert_banner(data)
    show_freshness(data)
    st.caption(f"Issued {frame['issue_time'].iloc[0]} | target "
               f"{frame['target_time'].iloc[0]}")
    summary = forecast_summary(frame)
    columns = st.columns(4)
    for column, (label, value) in zip(columns, summary.items()):
        column.metric(label, value)

    st.markdown(icon_heading("⇄", "Current vs 24-hour forecast",
                             "Live conditions compared with the forecast"),
                unsafe_allow_html=True)
    current = frame.set_index("metric")["persistence"].astype(float)
    future = frame.set_index("metric")["forecast"].astype(float)
    compare = st.columns(4)
    for i, metric in enumerate(["temp_c", "humidity", "aqi", "rain_prob"]):
        current_value = current.get(metric)
        future_value = future.get(metric)
        compare[i].metric(
            metric_label(metric),
            forecast_value(future_value, metric),
            f"now {forecast_value(current_value, metric)}")

    st.markdown(icon_heading("↗", "24-hour forecast timeline",
                             "Explore recent issued forecasts"),
                unsafe_allow_html=True)
    timeline_metric = st.selectbox("Timeline metric", sorted(frame["metric"]),
                                   format_func=metric_label)
    timeline = forecast_timeline(data["forecast"], timeline_metric)
    if timeline is None:
        st.info("No historical forecast timeline is available.")
    else:
        st.line_chart(timeline.set_index("issue_time")["forecast"])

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
        headline = html.escape(str(report["headline"]))
        body = html.escape(str(report["body"]))
        source = html.escape(str(report["source"]))
        created = html.escape(str(report["created_at"]))
        st.markdown(
            f'<div class="weather-report-card"><h3>{headline}</h3>'
            f'<p>{body}</p><small>{source} | {created}</small></div>',
            unsafe_allow_html=True)
    else:
        st.info("No report log rows are available.")

        st.markdown(icon_heading("◉", "Report", "News-style weather report"),
                    unsafe_allow_html=True)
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


def show_activity(data, router):
    st.markdown(icon_heading("◫", "Agent activity",
                             "Forecast, report, call, and service status"),
                unsafe_allow_html=True)
    forecast = latest_forecast(data["forecast"])
    report = latest_report(data["reports"])
    event = latest_drift_event(data["drift_events"])
    calls = failed_calls(data["calls"])
    columns = st.columns(4)
    columns[0].metric("Latest forecast",
                      str(forecast["issue_time"].iloc[0]) if forecast is not None else "N/A")
    columns[1].metric("Latest report",
                      str(report["created_at"]) if report is not None else "N/A")
    columns[2].metric("Failed calls", 0 if calls is None else len(calls))
    columns[3].metric("Latest drift action",
                      str(event["action"]) if event is not None else "None")

    st.subheader("Model and service status")
    try:
        from src.training.train import load_router
        project, _ = get_fs()
        router = load_router(project.get_model_registry())
        if router is None:
            st.warning("Model router is unavailable.")
        else:
            rows = [{"target": target, "candidate": entry["candidate"],
                     "version": entry.get("version", 0)}
                    for target, entry in router["targets"].items()]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.caption(f"Router validation start: {router.get('validation_start', 'N/A')}")
    except Exception as exc:
        st.warning(f"Model router unavailable: {type(exc).__name__}: {exc}")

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
    st.markdown(icon_heading("↗", "Latest drift measurements",
                             "Model and feature distribution health"),
                unsafe_allow_html=True)
    metrics = latest_drift_metrics(data["drift_metrics"])
    if metrics is None:
        st.info("No drift measurements are available.")
    else:
        status, detail = drift_health(data["drift_metrics"])
        st.metric("Drift health", status, detail)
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
        st.info("Live model explanations are paused to keep the dashboard lightweight.")
        st.subheader("How explanations work")
        st.write(
            "Sklearn candidates use SHAP mean absolute impact. "
            "LSTM candidates use local permutation impact across sequence features."
        )
        st.caption(
            "Run src/analysis/explain.py in the training environment to generate "
            "full model explanations without loading large artifacts into the public app."
        )
        return
    st.markdown(icon_heading("◎", "Model explanation",
                             "Feature impact for the latest routed forecast"),
                unsafe_allow_html=True)
    metric = st.selectbox("Metric", sorted(explanations))
    frame = explanations[metric].sort_values("importance", ascending=False)
    method = frame["method"].iloc[0]
    if method == "baseline":
        st.info("The routed candidate is the naive baseline, so there are no model features.")
        return
    st.caption(f"Method: {method}")
    st.subheader("Why this forecast?")
    top = frame.head(5)
    st.caption("Top feature impacts for the latest issue hour")
    st.metric("Largest impact", str(top.iloc[0]["feature"]))
    st.bar_chart(frame.set_index("feature")["importance"])
    st.dataframe(frame, hide_index=True, width="stretch")


def show_eda():
    st.markdown(icon_heading("▦", "Exploratory data analysis",
                             "Historical patterns and source diagnostics"),
                unsafe_allow_html=True)
    html = Path("reports/eda")
    files = sorted(html.glob("*.html"))
    if not files:
        st.info("No EDA HTML reports have been generated.")
        return
    descriptions = {
        "aqi_daily.html": "Daily mean AQI by Open-Meteo and OpenWeather.",
        "hourly_profile.html": "Average daily temperature, humidity, UV, and AQI profiles.",
        "aqi_by_month.html": "AQI distributions by calendar month.",
        "rain_by_month.html": "Share of rainy hours by month.",
        "openweather_gaps.html": "OpenWeather PM2.5 missing-data gaps.",
    }
    selected = st.selectbox("EDA report", [f.name for f in files])
    st.caption(descriptions.get(selected, "Generated exploratory data analysis report."))
    st.iframe(html / selected, width="stretch", height=650)


def main():
    configure_secrets()
    st.markdown(
        '<div class="weather-title"><h1>AgentWeather</h1>'
        '<p>24-hour forecasts, alerts, reports and drift monitoring</p></div>',
        unsafe_allow_html=True)
    try:
        data, errors = dashboard_data()
    except Exception as exc:
        st.error(f"Could not connect to Hopsworks: {type(exc).__name__}: {exc}")
        st.stop()

    if errors:
        with st.expander("Data access warnings"):
            for name, error in errors.items():
                st.warning(f"{name}: {error}")

    latest = latest_forecast(data["forecast"])
    if latest is not None:
        apply_weather_theme(latest)

    section = st.pills(
        "Dashboard section",
        ["Forecast", "Report & alerts", "Agent activity", "Drift", "Explanations", "EDA"],
        default="Forecast",
        format_func=lambda label: f"{SECTION_ICONS[label]}  {label}",
        label_visibility="collapsed",
        width="stretch")
    if section == "Forecast":
        show_forecast(data)
    elif section == "Report & alerts":
        show_report_alerts(data)
    elif section == "Agent activity":
        show_activity(data, None)
    elif section == "Drift":
        show_drift(data)
    elif section == "Explanations":
        explanations, explanation_errors = explanation_data()
        show_explanations(explanations, explanation_errors)
    elif section == "EDA":
        show_eda()
    st.markdown(footer_html(), unsafe_allow_html=True)


if __name__ == "__main__":
    main()
