"""Fuse the three sources into ONE record per timestamp.

Strategy (document this in the README):
  - temperature, humidity, wind speed, pressure, precipitation: mean of the sources that have a value
  - wind direction: circular mean (so 350 deg and 10 deg average to 0, not 180)
  - UV index: Open-Meteo only (no other source provides it)
  - AQI: priority order, never averaged (sources use different methods):
        1) Open-Meteo US AQI (live AND history, so training and live data stay consistent)
        2) AQICN station (live only, no history; used when Open-Meteo is missing)
        3) US AQI computed from OpenWeather PM2.5
    The column `aqi_source` records which one was used.
  - pollutants pm2_5, pm10 (ug/m3): first available of OpenWeather, Open-Meteo; o3, no2: OpenWeather
    (AQICN pollutant values are AQI sub-indices, not ug/m3, so they are NOT mixed in)
  - the per-source columns (temp_ow, temp_om, ...) are KEPT in raw_observations
"""
import numpy as np
import pandas as pd

# EPA PM2.5 breakpoints (ug/m3 -> US AQI), 2024 revision
_PM25_X = [0, 9.0, 9.1, 35.4, 35.5, 55.4, 55.5, 125.4, 125.5, 225.4, 225.5, 325.4]
_PM25_Y = [0, 50, 51, 100, 101, 150, 151, 200, 201, 300, 301, 500]


def pm25_to_aqi(pm25):
    """Convert PM2.5 (ug/m3) to US AQI. NaN stays NaN."""
    x = np.floor(np.asarray(pm25, dtype=float) * 10) / 10
    return np.interp(x, _PM25_X, _PM25_Y)


def _existing(df, cols):
    return [c for c in cols if c in df.columns]


def mean_of(df, cols):
    cols = _existing(df, cols)
    if not cols:
        return pd.Series(np.nan, index=df.index)
    return df[cols].mean(axis=1)


def first_valid(df, cols):
    cols = _existing(df, cols)
    if not cols:
        return pd.Series(np.nan, index=df.index)
    return df[cols].bfill(axis=1).iloc[:, 0]


def circular_mean_deg(df, cols):
    cols = _existing(df, cols)
    if not cols:
        return pd.Series(np.nan, index=df.index)
    rad = np.deg2rad(df[cols].astype(float))
    s, c = np.sin(rad).mean(axis=1), np.cos(rad).mean(axis=1)
    deg = np.round(np.rad2deg(np.arctan2(s, c)), 6) % 360
    return pd.Series(deg, index=df.index)


def fuse_frame(df):
    """df: indexed by hourly time, with source columns ending in _ow / _aqicn / _om.
    Returns a copy with the fused columns added. Works for one row (live) or many (backfill)."""
    out = df.copy()
    out["temperature"] = mean_of(df, ["temp_ow", "temp_om"])
    out["humidity"] = mean_of(df, ["humidity_ow", "humidity_om"])
    out["wind_speed"] = mean_of(df, ["wind_speed_ow", "wind_speed_om"])
    out["wind_direction"] = circular_mean_deg(df, ["wind_dir_ow", "wind_dir_om"])
    out["pressure"] = mean_of(df, ["pressure_ow", "pressure_om"])
    out["precipitation"] = mean_of(df, ["precip_ow", "precip_om"])
    out["uv_index"] = first_valid(df, ["uv_om"])

    out["pm2_5"] = first_valid(df, ["pm2_5_ow", "pm2_5_om"])
    out["pm10"] = first_valid(df, ["pm10_ow", "pm10_om"])
    out["o3"] = first_valid(df, ["o3_ow"])
    out["no2"] = first_valid(df, ["no2_ow"])

    aqi_ow = pd.Series(pm25_to_aqi(df["pm2_5_ow"]) if "pm2_5_ow" in df.columns else np.nan,
                       index=df.index)
    candidates = pd.DataFrame({
        "openmeteo": df["aqi_om"] if "aqi_om" in df.columns else np.nan,
        "aqicn": df["aqi_aqicn"] if "aqi_aqicn" in df.columns else np.nan,
        "openweather_pm2_5": aqi_ow,
    }, index=df.index)
    out["aqi"] = candidates.bfill(axis=1).iloc[:, 0]
    out["aqi_source"] = candidates.notna().idxmax(axis=1).where(candidates.notna().any(axis=1))
    return out


def fuse_records(records):
    """records: list of dicts from the fetch functions (empty dicts are ignored).
    Merges records with the same hour and returns a one-row-per-hour DataFrame."""
    records = [r for r in records if r]
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records).drop(columns=["station_aqicn", "station_km_aqicn"], errors="ignore")
    df = df.groupby("time").first()       # first non-null value per column
    return fuse_frame(df)


if __name__ == "__main__":
    from src import sources

    fused = fuse_records([sources.fetch_openweather(), sources.fetch_aqicn(), sources.fetch_openmeteo()])
    pd.set_option("display.width", 200)
    print(fused.T)