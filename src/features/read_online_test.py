"""Can we read stored rows back from the online store?"""
from src.utils.hops import get_fs

_, fs = get_fs()
fg = fs.get_feature_group("weather_features", version=3)
df = fg.read(online=True)
print("shape:", df.shape)
print(df[["ts_utc", "hour_id", "temp_c", "aqi_om", "aq_lhr_pm25_aqi"]].to_string(index=False))