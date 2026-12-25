"""Are stored live values revised later? Compare stored PM2.5 with a fresh download."""
import pandas as pd

from src.features.load import load_features
from src.features.sources import fetch_open_meteo_air

df = load_features(refresh=True)
fresh = fetch_open_meteo_air(past_days=6)
both = pd.concat([df["om_pm25"].rename("stored"), fresh["om_pm25"].rename("fresh")],
                 axis=1, join="inner").dropna()
both = both[both.index >= both.index.max() - pd.Timedelta(days=5)]
both["diff"] = both["fresh"] - both["stored"]
print(len(both), "hours compared")
print("mean abs difference:", round(both["diff"].abs().mean(), 1),
      "| mean difference (fresh - stored):", round(both["diff"].mean(), 1))
print(both.resample("D").mean().round(1).to_string())