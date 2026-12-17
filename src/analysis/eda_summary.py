"""First look at the stored history: coverage, ranges, missing data, seasons."""
import pandas as pd

from src.features.load import load_features

df = load_features(refresh=True)
print("rows:", len(df), "| from", df.index.min(), "to", df.index.max())
full = pd.date_range(df.index.min(), df.index.max(), freq="h", tz="UTC")
print("missing hours in the index:", len(full.difference(df.index)))

core = ["temp_c", "humidity", "wind_kmh", "uv_index", "precip_mm",
        "om_pm25", "ow_pm25", "aqi_om", "aqi_ow"]
print("\nsummary of the core columns:")
print(df[core].describe().round(1).T.to_string())

print("\nshare of missing values per column (%), only columns with gaps:")
nulls = (df.isna().mean() * 100).round(1)
print(nulls[nulls > 0].sort_values(ascending=False).to_string())

print("\nhours with rain (> 0.1 mm):", round((df["precip_mm"] > 0.1).mean() * 100, 1), "%")

print("\nmonthly means:")
cols = ["temp_c", "humidity", "wind_kmh", "uv_index", "precip_mm", "aqi_om", "aqi_ow"]
print(df[cols].groupby(df.index.month).mean().round(1).to_string())

print("\nAQI sources: correlation", round(df["aqi_om"].corr(df["aqi_ow"]), 3),
      "| mean difference (OpenWeather minus Open-Meteo):",
      round((df["aqi_ow"] - df["aqi_om"]).mean(), 1))