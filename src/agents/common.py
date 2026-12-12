"""Shared pieces for the four agents: run context, helpers, and the shared state that is saved
in the Forecast Ledger between runs (one `state` row is appended at the end of every run)."""
import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src import config, store

PKT = "Asia/Karachi"
NUMERIC_TARGETS = config.METRICS + ["wind_sin", "wind_cos"]
FORECAST_METRICS = config.METRICS + ["wind_direction", "rain_probability"]


@dataclass
class Ctx:
    log: object                       # RunLog
    run_id: str
    now: pd.Timestamp                 # UTC (naive), floored to the hour
    state: dict                       # shared state, loaded from / saved to the Forecast Ledger
    cache: dict = field(default_factory=dict)

    def all_df(self):
        """The weather_features table on a strict hourly grid (loaded once per run)."""
        if "all_df" not in self.cache:
            df = store.read_table("weather_features")
            # Hopsworks writes are asynchronous jobs: rows written seconds ago by the feature pipeline of this
            # same run are not readable yet, so the pipeline hands them over in memory (cache["fresh_feats"])
            fresh = self.cache.get("fresh_feats")
            if fresh is not None and len(fresh):
                df = fresh if df is None else fresh.combine_first(df)
            self.cache["all_df"] = None if df is None else df.sort_index().asfreq("h")
        return self.cache["all_df"]


# ------------------------------------------------------------------ shared state in the ledger
def load_state():
    led = store.read_rows("forecast_ledger")
    if led is None or "kind" not in led.columns:
        return {}
    st = led[led["kind"] == "state"]
    if st.empty:
        return {}
    try:
        return json.loads(st.iloc[-1]["payload"])
    except Exception:
        return {}


def save_state(log, state):
    log.add("forecast_ledger", kind="state", payload=json.dumps(state, default=str))


# ------------------------------------------------------------------ small helpers
def to_local(ts, fmt="%a %H:%M"):
    """UTC timestamp (or ISO string) -> Karachi local time text."""
    return pd.Timestamp(ts).tz_localize("UTC").tz_convert(PKT).strftime(fmt)


def aqi_category(v):
    for hi, label in [(50, "Good"), (100, "Moderate"), (150, "Unhealthy for sensitive groups"),
                      (200, "Unhealthy"), (300, "Very unhealthy")]:
        if v <= hi:
            return label
    return "Hazardous"


def uv_category(v):
    for hi, label in [(2.9, "Low"), (5.9, "Moderate"), (7.9, "High"), (10.9, "Very high")]:
        if v <= hi:
            return label
    return "Extreme"


def compass(deg):
    return ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW",
            "W", "WNW", "NW", "NNW"][int((float(deg) % 360) / 22.5 + 0.5) % 16]


def circular_mean(deg):
    rad = np.deg2rad(np.asarray(deg, dtype=float))
    return float(np.rad2deg(np.arctan2(np.nanmean(np.sin(rad)), np.nanmean(np.cos(rad)))) % 360)