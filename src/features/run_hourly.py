"""Hourly job: fetch, transform, and write new hours to the Feature Store."""
import sys

from src.features.sources import fetch_all
from src.features.store import get_fg, new_rows, prepare, stored_max_hour
from src.features.transform import add_features, fuse, impute, merge_sources
from src.utils.hops import get_fs


def main():
    frames, errors = fetch_all()
    if all(df.empty for df in frames.values()):
        print("All sources failed:", errors)
        sys.exit(1)
    if errors:
        print("Some sources failed (continuing):", errors)

    raw = merge_sources(frames)
    feats = add_features(impute(fuse(raw)))
    raw_df, feat_df = prepare(raw), prepare(feats)

    _, fs = get_fs()
    fg_feat = get_fg(fs, "weather_features", "Fused, imputed hourly features for Lahore")
    fg_raw = get_fg(fs, "raw_observations", "Merged raw source columns, one row per UTC hour")

    last = stored_max_hour(fg_feat)
    feat_new, raw_new = new_rows(feat_df, last), new_rows(raw_df, last)
    if feat_new.empty:
        print("Nothing new to write (latest hour already stored).")
        return
    print(f"Writing {len(feat_new)} new hour(s): "
          f"{feat_new['ts_utc'].min()} -> {feat_new['ts_utc'].max()}")
    fg_raw.insert(raw_new, write_options={"start_offline_materialization": False})
    fg_feat.insert(feat_new, write_options={"start_offline_materialization": False})

    print("Done.")


if __name__ == "__main__":
    main()