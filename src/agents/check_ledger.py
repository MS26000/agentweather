from src.utils.hops import get_fs

_, fs = get_fs()
df = fs.get_feature_group("forecast_ledger", version=1).read(online=True)
print("ledger rows:", df.shape)
print(df.sort_values(["issue_time", "metric"]).tail(8)[
    ["issue_time", "metric", "target_time", "forecast", "persistence", "model"]
].to_string(index=False))