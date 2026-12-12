"""Hourly feature pipeline: fetch -> fuse -> store raw -> impute -> features -> store features.

Run:   python -m src.feature_pipeline
Safe to run twice in the same hour (upsert by time).
"""
from src import sources, store
from src.backfill import build_feature_table
from src.fuse import fuse_records

WINDOW_HOURS = 24 * 7      # history needed for lags / rolling windows / imputation
UPDATE_ROWS = 96           # recent rows re-written each run (targets of older rows get filled in)


def run():
    new = fuse_records([sources.fetch_openweather(), sources.fetch_aqicn(), sources.fetch_openmeteo()])
    if new.empty:
        print("All sources are down this hour; nothing ingested.")
        return None
    store.upsert("raw_observations", new)

    stored = store.read_table("raw_observations")
    # Hopsworks may still be materialising the row we just wrote, so always include `new` ourselves
    raw = (new if stored is None else new.combine_first(stored)).sort_index().tail(WINDOW_HOURS)
    feats = build_feature_table(raw)
    store.upsert("weather_features", feats.tail(UPDATE_ROWS))

    latest = feats.index.max()
    print(f"Ingested hour {new.index.max()} | AQI source: {new['aqi_source'].iloc[0]} | "
          f"features up to {latest} | rows in window: {len(raw)}")
    return feats


if __name__ == "__main__":
    run()