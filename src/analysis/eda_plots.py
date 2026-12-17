"""EDA charts saved as standalone HTML files in reports/eda/."""
from pathlib import Path

import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.features.load import load_features

OUT = Path("reports/eda")
OUT.mkdir(parents=True, exist_ok=True)
df = load_features()  # reads the local cache from the last run
local = df.index.tz_convert("Asia/Karachi")


def save(fig, name):
    fig.write_html(OUT / f"{name}.html", include_plotlyjs="cdn")
    print("saved", OUT / f"{name}.html")


# 1. Daily AQI by source
daily = df[["aqi_om", "aqi_ow"]].resample("D").mean()
fig = go.Figure()
for col, name in (("aqi_om", "Open-Meteo"), ("aqi_ow", "OpenWeather")):
    fig.add_scatter(x=daily.index, y=daily[col], name=name, mode="lines")
fig.update_layout(title="Daily mean AQI by source", yaxis_title="US AQI (computed)")
save(fig, "aqi_daily")

# 2. Average day by local hour
prof = df[["temp_c", "humidity", "uv_index", "aqi_om"]].groupby(local.hour.values).mean()
fig = make_subplots(rows=2, cols=2, subplot_titles=[
    "Temperature (°C)", "Humidity (%)", "UV index", "AQI (Open-Meteo)"])
for i, col in enumerate(prof.columns):
    fig.add_scatter(x=prof.index, y=prof[col], mode="lines+markers",
                    showlegend=False, row=i // 2 + 1, col=i % 2 + 1)
fig.update_layout(title="Average day in Lahore local time")
save(fig, "hourly_profile")

# 3. AQI by calendar month, both sources
m = df[["aqi_om", "aqi_ow"]].copy()
m["month"] = local.month.values
long = m.melt(id_vars="month", var_name="source", value_name="aqi").dropna()
save(px.box(long, x="month", y="aqi", color="source",
            title="AQI distribution by calendar month"), "aqi_by_month")

# 4. Rain by month
rain = (df["precip_mm"] > 0.1).groupby(local.month.values).mean() * 100
save(px.bar(x=rain.index, y=rain.values,
            labels={"x": "Month", "y": "% of hours with rain"},
            title="Share of rainy hours by month"), "rain_by_month")

# 5. Where OpenWeather PM2.5 is missing
gaps = df["ow_pm25"].isna().resample("D").sum()
save(px.bar(x=gaps.index, y=gaps.values,
            labels={"x": "Day", "y": "Hours missing"},
            title="Hours per day with no OpenWeather PM2.5"), "openweather_gaps")

# Diagnostics for the OpenWeather values
print("\nOpenWeather PM2.5 exactly 0:", int((df["ow_pm25"] == 0).sum()), "hours")
print("largest OpenWeather PM2.5 values:")
print(df["ow_pm25"].nlargest(5).round(0).to_string())
missing = df["ow_pm25"].isna()
run_id = (missing != missing.shift()).cumsum()
runs = missing.groupby(run_id).agg(["first", "size"])
print("longest OpenWeather gaps (hours):",
      sorted(runs.loc[runs["first"], "size"], reverse=True)[:5])

gap_runs = runs[runs["first"]].copy()
gap_runs["start"] = missing.index.to_series().groupby(run_id).first().loc[gap_runs.index]
print("\nlongest OpenWeather gaps with start times:")
print(gap_runs.sort_values("size", ascending=False).head(8)[["start", "size"]].to_string())
print("gap-length counts:", gap_runs["size"].value_counts().head(6).to_dict())

print("\nOpen-Meteo PM2.5 max on Jan 20-22:",
      round(df.loc["2026-01-20":"2026-01-22", "om_pm25"].max(), 0))
print("Open-Meteo PM2.5 overall peak:", df["om_pm25"].idxmax(),
      round(df["om_pm25"].max(), 0))