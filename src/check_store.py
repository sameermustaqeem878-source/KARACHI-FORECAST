"""Show what is really inside Hopsworks (and the real error if a table can't be read).
Run:  python -m src.check_store"""
import os

os.environ["STORE_BACKEND"] = "hopsworks"

from src import store

store.BACKEND = "hopsworks"
for name in ["raw_observations", "weather_features", "forecasts", "forecast_ledger", "agent_activity",
             "agent_call_log", "failure_log", "alerts", "weather_reports", "drift_log", "champions"]:
    try:
        df = store._fg(name).read()
        last = df["time"].max() if "time" in df.columns and len(df) else None
        print(f"{name:18s} rows={len(df):6d}  newest={last}")
    except Exception as e:
        print(f"{name:18s} ERROR {type(e).__name__}: {str(e)[:300]}")