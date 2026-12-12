"""One-time: copy the local data (data_store/*.csv) and the champion models (models/) to Hopsworks.

Run:  python -m src.migrate_to_hopsworks            (takes a few minutes: every insert is a Hopsworks job)
After this, the GitHub Actions jobs use STORE_BACKEND=hopsworks and find the same data and models.
"""
import time
from datetime import datetime, timezone

import pandas as pd

from src import registry, store

TIME_TABLES = ["raw_observations", "weather_features", "forecasts"]


def main():
    local = {}
    for name in TIME_TABLES:
        local[name] = store.read_table(name)            # backend is still "local" here
    logs = {}
    for name in store.LOG_TABLES:
        p = store.DATA_DIR / f"{name}.csv"
        logs[name] = pd.read_csv(p) if p.exists() else None
    champs = registry.load_champions()

    store.BACKEND = "hopsworks"                        # from here on everything goes to Hopsworks
    for name, df in local.items():
        if df is None:
            print(f"{name}: nothing local, skipped")
            continue
        t0 = time.time()
        store.upsert(name, df)
        print(f"{name}: {len(df)} rows uploaded ({time.time() - t0:.0f}s)")
    for name, df in logs.items():
        if df is None or df.empty or name == "champions":
            continue
        t0 = time.time()
        df = df.drop(columns=[c for c in ("event_id",) if c in df.columns])
        df["time"] = pd.to_datetime(df["time"], utc=True)
        store.append_rows(name, df.to_dict("records"))
        print(f"{name}: {len(df)} rows uploaded ({time.time() - t0:.0f}s)")
    if champs:
        t0 = time.time()
        registry.save_champions(champs)
        print(f"model registry: {len(champs)} champions uploaded ({time.time() - t0:.0f}s)")
    print("DONE. Check the Feature Store / Model Registry tabs in your Hopsworks project.")


if __name__ == "__main__":
    main()