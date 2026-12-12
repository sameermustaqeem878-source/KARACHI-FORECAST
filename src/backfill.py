"""Backfill: run the SAME fuse -> impute -> features -> targets code over past dates.

Run once:   python -m src.backfill              (last 92 days)
            python -m src.backfill --days 365   (a full year; more data = better models)
"""
import argparse

import pandas as pd

from src import history, store
from src.features import add_targets, build_features
from src.fuse import fuse_frame
from src.impute import impute


def build_feature_table(raw):
    """raw_observations -> weather_features (with targets). Shared with the hourly pipeline."""
    return add_targets(build_features(impute(raw)))


def report(feats):
    target_cols = [c for c in feats.columns if c.startswith("target_")]
    no_target = feats[target_cols].isna().all(axis=1).sum()
    print("\n--- Backfill report ---")
    print("rows:", len(feats), "| from", feats.index.min(), "to", feats.index.max())
    print("duplicate timestamps:", int(feats.index.duplicated().sum()))
    print("rows imputed (n_imputed > 0):", int((feats["n_imputed"] > 0).sum()))
    print("rows without target (should be 24):", int(no_target))
    print("missing share per column (top 5):")
    print(feats.isna().mean().sort_values(ascending=False).head(5).round(3).to_string())


def run(past_days=92):
    om = history.fetch_openmeteo_history(past_days)
    ow = history.fetch_openweather_history(past_days)
    if om.empty and ow.empty:
        raise SystemExit("No historical data could be fetched (check internet / API keys).")
    print(f"Open-Meteo rows: {len(om)} | OpenWeather rows: {len(ow)}")

    raw = fuse_frame(pd.concat([om, ow], axis=1).sort_index())
    store.upsert("raw_observations", raw)
    feats = build_feature_table(raw)
    store.upsert("weather_features", feats)
    report(feats)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=92, help="how many past days to fetch")
    run(ap.parse_args().days)