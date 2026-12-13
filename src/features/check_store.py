"""Read both feature groups back to verify what was stored."""
from src.utils.hops import get_fs

_, fs = get_fs()
for name in ("raw_observations", "weather_features"):
    df = fs.get_feature_group(name, version=3).read(online=True)
    print(name, "| shape:", df.shape)
    print(df.sort_values("ts_utc").tail(3).iloc[:, :6].to_string(index=False))