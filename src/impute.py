"""Imputation of missing values (API downtime, sensor gaps). Documented strategy:

  1. Reindex to a strict hourly grid, so every missing hour becomes an explicit NaN row.
  2. Wind direction is converted to sin/cos first (so 359 and 1 degrees interpolate correctly).
  3. Short gaps (<= 6 h): linear interpolation (inside the data only, never extrapolated).
     Precipitation: gaps of <= 3 h are filled with 0 mm.
  4. Longer gaps: copy the value from the same hour the previous day (shift 24 h).
  5. Anything still missing stays NaN (such rows are dropped at training time).
  6. `n_imputed` = how many of the base columns were missing in that row BEFORE imputation.
  7. Values are clipped to physical ranges (humidity 0-100, no negatives).
"""
import numpy as np
import pandas as pd

INPUT_COLS = ["aqi", "temperature", "precipitation", "humidity", "uv_index", "wind_speed",
              "wind_direction", "pressure", "pm2_5", "pm10", "o3", "no2"]
INTERP_LIMIT = 6
PRECIP_ZERO_LIMIT = 3


def _short_gaps(s, limit):
    """True for missing values that belong to a gap of at most `limit` hours."""
    na = s.isna()
    length = na.groupby((~na).cumsum()).transform("sum")
    return na & (length <= limit)


def impute(raw):
    """raw: DataFrame indexed by time with the fused columns. Returns a gap-free hourly frame."""
    df = raw[[c for c in INPUT_COLS if c in raw.columns]].astype(float).copy()
    df = df.reindex(pd.date_range(df.index.min(), df.index.max(), freq="h"))
    df.index.name = "time"

    rad = np.deg2rad(df["wind_direction"])
    df["wind_sin"], df["wind_cos"] = np.sin(rad), np.cos(rad)
    df = df.drop(columns="wind_direction")

    df["n_imputed"] = df.isna().sum(axis=1)

    df["precipitation"] = df["precipitation"].mask(_short_gaps(df["precipitation"], PRECIP_ZERO_LIMIT), 0.0)
    for c in df.columns.drop(["n_imputed", "precipitation"]):
        filled = df[c].interpolate(limit_area="inside")
        df[c] = df[c].mask(_short_gaps(df[c], INTERP_LIMIT), filled)
    for c in df.columns.drop("n_imputed"):
        df[c] = df[c].fillna(df[c].shift(24))

    norm = np.hypot(df["wind_sin"], df["wind_cos"]).replace(0, np.nan)   # keep (sin, cos) unit length
    df["wind_sin"], df["wind_cos"] = df["wind_sin"] / norm, df["wind_cos"] / norm

    df["humidity"] = df["humidity"].clip(0, 100)
    for c in ["aqi", "precipitation", "uv_index", "wind_speed", "pm2_5", "pm10", "o3", "no2"]:
        df[c] = df[c].clip(lower=0)
    df["wind_direction"] = (np.rad2deg(np.arctan2(df["wind_sin"], df["wind_cos"])) + 360) % 360
    return df