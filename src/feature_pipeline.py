"""Hourly feature pipeline: fetch -> fuse -> store raw -> impute -> features -> store features.

Run:   python -m src.feature_pipeline
Safe to run twice in the same hour (upsert by time).
Hours missed by earlier runs are filled from Open-Meteo history.
"""
import pandas as pd

from src import history, sources, store
from src.backfill import build_feature_table
from src.fuse import fuse_frame, fuse_records

WINDOW_HOURS = 24 * 7      # history needed for lags / rolling windows / imputation
UPDATE_ROWS = 96           # recent rows re-written each run (targets of older rows get filled in)


def fill_gaps(raw):
    """Add the hours missing from the last week (skipped or failed runs). Stored rows are not changed."""
    end = raw.index.max()
    gaps = pd.date_range(end - pd.Timedelta(hours=WINDOW_HOURS - 1), end, freq="h").difference(raw.index)
    if gaps.empty:
        return raw
    om = history.fetch_openmeteo_history(past_days=8)
    if om.empty:
        print(f"{len(gaps)} hours missing and history is unavailable; continuing with gaps.")
        return raw
    repair = fuse_frame(om)
    repair = repair[repair.index.isin(gaps)]
    if repair.empty:
        return raw
    repair.index.name = "time"
    store.upsert("raw_observations", repair)
    print(f"Filled {len(repair)} of {len(gaps)} missing hours from Open-Meteo history.")
    return raw.combine_first(repair).sort_index()


def run():
    new = fuse_records([sources.fetch_openweather(), sources.fetch_aqicn(), sources.fetch_openmeteo()])
    if new.empty:
        print("All sources are down this hour; nothing ingested.")
        return None
    store.upsert("raw_observations", new)

    stored = store.read_table("raw_observations")
    # Hopsworks may still be materialising the row we just wrote, so always include `new` ourselves
    raw = (new if stored is None else new.combine_first(stored)).sort_index()
    raw = fill_gaps(raw).tail(WINDOW_HOURS)
    feats = build_feature_table(raw)
    store.upsert("weather_features", feats.tail(UPDATE_ROWS))

    latest = feats.index.max()
    print(f"Ingested hour {new.index.max()} | AQI source: {new['aqi_source'].iloc[0]} | "
          f"features up to {latest} | rows in window: {len(raw)}")
    return feats


if __name__ == "__main__":
    run()