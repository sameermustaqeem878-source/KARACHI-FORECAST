"""Feature engineering + 24-hour-ahead targets.

Every row (time t) describes the weather NOW. target_X = value of X at t+24h.
The newest 24 rows have no target yet (t+24 is in the future) -> they are used for forecasting only.
"""
import numpy as np
import pandas as pd

from src import config

BASE_COLS = ["aqi", "temperature", "precipitation", "humidity", "uv_index", "wind_speed",
             "pressure", "pm2_5", "pm10", "o3", "no2", "wind_sin", "wind_cos"]
ROLL_COLS = ["aqi", "temperature", "humidity", "wind_speed", "pressure", "pm2_5"]
DIFF_COLS = ROLL_COLS + ["uv_index"]
LAG_COLS = ["aqi", "temperature", "precipitation", "humidity", "uv_index",
            "wind_speed", "wind_sin", "wind_cos"]
TARGET_COLS = config.METRICS + ["wind_sin", "wind_cos"]
RAIN_MM = 0.1          # rain / no-rain threshold for the rain-probability classifier
HORIZON = 24


def build_features(df):
    """df: output of impute() (hourly, gap-free). Returns the feature table (no targets)."""
    f = {c: df[c] for c in BASE_COLS}
    idx = df.index

    # time features
    f["hour"], f["day"], f["month"], f["dayofweek"] = idx.hour, idx.day, idx.month, idx.dayofweek
    f["hour_sin"], f["hour_cos"] = np.sin(2 * np.pi * idx.hour / 24), np.cos(2 * np.pi * idx.hour / 24)
    f["month_sin"], f["month_cos"] = np.sin(2 * np.pi * idx.month / 12), np.cos(2 * np.pi * idx.month / 12)

    # derived features: rate of change, rolling mean/std, lag 24
    for c in DIFF_COLS:
        f[f"{c}_diff1"] = df[c].diff(1)
        f[f"{c}_diff3"] = df[c].diff(3)
    for c in ROLL_COLS:
        for w in (3, 6, 24):
            r = df[c].rolling(w, min_periods=max(2, w // 2))
            f[f"{c}_roll{w}"] = r.mean()
            f[f"{c}_std{w}"] = r.std()
    for c in LAG_COLS:
        f[f"{c}_lag24"] = df[c].shift(24)          # = the naive baseline for the t+24 target
    f["precip_sum24"] = df["precipitation"].rolling(24, min_periods=12).sum()
    f["n_imputed"] = df["n_imputed"]
    return pd.DataFrame(f, index=idx)


def add_targets(feats):
    """Add target_<col> = value 24 h ahead. Last 24 rows get NaN targets (forecast rows)."""
    t = {}
    for c in TARGET_COLS:
        t[f"target_{c}"] = feats[c].shift(-HORIZON)
    ahead_rain = feats["precipitation"].shift(-HORIZON)
    t["target_rain"] = (ahead_rain >= RAIN_MM).astype(float).where(ahead_rain.notna())
    return pd.concat([feats, pd.DataFrame(t, index=feats.index)], axis=1)