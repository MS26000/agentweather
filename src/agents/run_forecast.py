"""Hourly forecast job: forecast from the newest stored hour and write the ledger."""
import sys

import pandas as pd

from src.agents.forecast import forecast, latest_issue_hour, load_models
from src.agents.ledger import (HORIZON, get_ledger, hour_id, last_issued,
                               latest_complete, ledger_rows)
from src.features.load import load_features
from src.training.train import load_router
from src.utils.hops import get_fs


def main():
    df = load_features(refresh=True)
    project, fs = get_fs()
    t_last = latest_issue_hour(df)
    fg = get_ledger(fs)
    done = last_issued(fg)
    if done is not None and done >= hour_id(t_last) and latest_complete(fg, hour_id(t_last)):
        print("Already forecast for", t_last)
        return
    mr = project.get_model_registry()
    router = load_router(mr)
    if router is None:
        print("No router in the registry: run the training job first.")
        sys.exit(1)
    cache = load_models(mr, router)
    fc, bl = forecast(df, pd.DatetimeIndex([t_last]), router, cache)
    rows = ledger_rows(fc, bl, router, pd.Timestamp.now(tz="UTC"))
    fg.insert(rows, write_options={"start_offline_materialization": False})
    print("Forecast issued for", t_last, "-> target", t_last + HORIZON)
    print(fc.iloc[0].round(2).to_dict())


if __name__ == "__main__":
    main()