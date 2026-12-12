"""Storage layer. Same functions for both backends:

  STORE_BACKEND=local       (default) -> CSV files in ./data_store/   (works with no internet)
  STORE_BACKEND=hopsworks   -> Hopsworks Feature Store feature groups (needs Hopsworks to be up)

Tables (feature groups): raw_observations, weather_features, forecast_ledger,
                         agent_call_log, failure_log, drift_log, alerts
All tables are indexed by `time` (UTC, hourly or event time) and are upserted by that key.
"""
import os
from pathlib import Path

import pandas as pd

BACKEND = os.getenv("STORE_BACKEND", "local")
DATA_DIR = Path(os.getenv("DATA_DIR", "data_store"))

_fs = None


def _feature_store():
    global _fs
    if _fs is None:
        import hopsworks
        from src import config
        project = hopsworks.login(api_key_value=config.HOPSWORKS_API_KEY,
                                  project=config.HOPSWORKS_PROJECT)
        _fs = project.get_feature_store()
    return _fs


def _fg(name):
    return _feature_store().get_or_create_feature_group(
        name=name, version=1, primary_key=["time"], event_time="time", description=name)


def read_table(name):
    """Return the whole table as a DataFrame indexed by time, or None if it doesn't exist yet."""
    if BACKEND == "hopsworks":
        try:
            df = _fg(name).read()
        except Exception:
            return None
        if df is None or df.empty:
            return None
        df["time"] = pd.to_datetime(df["time"]).dt.tz_localize(None)
        return df.set_index("time").sort_index()
    path = DATA_DIR / f"{name}.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, index_col="time", parse_dates=["time"]).sort_index()


def upsert(name, df):
    """Insert rows; rows with an existing `time` are updated (new non-null values win)."""
    if df is None or df.empty:
        return
    df = df.copy()
    df.index.name = "time"
    if BACKEND == "hopsworks":
        _fg(name).insert(df.reset_index())      # Hopsworks upserts on the primary key
        return
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    old = read_table(name)
    merged = df if old is None else df.combine_first(old)
    merged.sort_index().to_csv(DATA_DIR / f"{name}.csv")