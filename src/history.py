"""Historical data for the backfill. Returns frames indexed by hourly UTC time, with the SAME
column names as the live fetchers in sources.py (so the same fuse/impute/feature code is reused).

  Open-Meteo : weather + UV + US AQI + PM
                 - last 92 days: regular forecast API (past_days)
                 - older (up to ~Aug 2022): Historical Forecast API + Air Quality API (start_date/end_date)
  OpenWeather: air-pollution history (PM2.5, PM10, O3, NO2); weather history is not on the free plan
  AQICN      : no history API -> only the live pipeline fills those columns
"""
import time
from datetime import date, timedelta

import pandas as pd

from src import config
from src.sources import _get

OM_WEATHER = {"temperature_2m": "temp_om", "relative_humidity_2m": "humidity_om",
              "precipitation": "precip_om", "wind_speed_10m": "wind_speed_om",
              "wind_direction_10m": "wind_dir_om", "uv_index": "uv_om",
              "surface_pressure": "pressure_om"}
OM_AIR = {"us_aqi": "aqi_om", "pm2_5": "pm2_5_om", "pm10": "pm10_om"}

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
HIST_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
EARLIEST = date(2022, 8, 1)     # global air-quality / historical-forecast coverage starts around here
CHUNK_DAYS = 90


def _now_hour():
    return pd.Timestamp.now("UTC").floor("h").tz_localize(None)


def _om_frame(payload, rename):
    df = pd.DataFrame(payload["hourly"]).set_index("time").rename(columns=rename)
    df.index = pd.to_datetime(df.index)
    df.index.name = "time"
    return df


def _recent(past_days):
    """Last <= 92 days from the regular APIs."""
    past_days = max(1, min(int(past_days), 92))
    common = {"latitude": config.LAT, "longitude": config.LON, "past_days": past_days,
              "forecast_days": 1, "timezone": "GMT"}
    parts = []
    w = _get(FORECAST_URL, {**common, "hourly": ",".join(OM_WEATHER)})
    if w:
        parts.append(_om_frame(w, OM_WEATHER))
    a = _get(AIR_URL, {**common, "hourly": ",".join(OM_AIR)})
    if a:
        parts.append(_om_frame(a, OM_AIR))
    return pd.concat(parts, axis=1) if parts else pd.DataFrame()


def _date_chunks(start, end, days=CHUNK_DAYS):
    s = start
    while s <= end:
        e = min(s + timedelta(days=days - 1), end)
        yield s, e
        s = e + timedelta(days=1)


def _older(past_days):
    """Older history in 90-day chunks using start_date / end_date."""
    end = pd.Timestamp.now("UTC").date() - timedelta(days=1)
    start = max(end - timedelta(days=int(past_days)), EARLIEST)
    parts = []
    for s, e in _date_chunks(start, end):
        common = {"latitude": config.LAT, "longitude": config.LON, "timezone": "GMT",
                  "start_date": s.isoformat(), "end_date": e.isoformat()}
        frames = []
        w = _get(HIST_FORECAST_URL, {**common, "hourly": ",".join(OM_WEATHER)})
        if w:
            frames.append(_om_frame(w, OM_WEATHER))
        a = _get(AIR_URL, {**common, "hourly": ",".join(OM_AIR)})
        if a:
            frames.append(_om_frame(a, OM_AIR))
        if frames:
            parts.append(pd.concat(frames, axis=1))
        print(f"  history chunk {s} .. {e}: {'ok' if frames else 'FAILED'}")
        time.sleep(1)
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts).sort_index()
    return df[~df.index.duplicated(keep="last")]


def fetch_openmeteo_history(past_days=92):
    recent = _recent(min(past_days, 92))
    if past_days <= 92:
        df = recent
    else:
        older = _older(past_days)
        if older.empty:
            df = recent
        elif recent.empty:
            df = older
        else:
            df = recent.combine_first(older)      # the regular API wins for the last 92 days
    if df.empty:
        return df
    return df[df.index <= _now_hour()].sort_index()


def fetch_openweather_history(past_days=92, chunk_days=30):
    end = int(time.time())
    start = end - past_days * 86400
    rows = []
    t0 = start
    while t0 < end:
        t1 = min(t0 + chunk_days * 86400, end)
        d = _get("https://api.openweathermap.org/data/2.5/air_pollution/history",
                 {"lat": config.LAT, "lon": config.LON, "start": t0, "end": t1,
                  "appid": config.OPENWEATHER_KEY})
        if d:
            for item in d.get("list", []):
                c = item["components"]
                rows.append({"time": pd.to_datetime(item["dt"], unit="s").floor("h"),
                             "pm2_5_ow": c["pm2_5"], "pm10_ow": c["pm10"],
                             "o3_ow": c["o3"], "no2_ow": c["no2"]})
        t0 = t1
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).groupby("time").mean()
    return df[df.index <= _now_hour()]