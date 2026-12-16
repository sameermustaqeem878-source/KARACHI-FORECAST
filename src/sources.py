import math
import time
import requests
import pandas as pd

from src import config

MAX_STATION_KM = 50  # reject an AQICN station farther than this from the city
MAX_READING_AGE_H = 3  # reject an AQICN reading older than this


def _get(url, params=None, retries=3):
    """GET with retries. Returns parsed JSON, or None if every try failed."""
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=20)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            print(f"request failed ({attempt + 1}/{retries}): {e}")
            time.sleep(2)
    return None


def haversine_km(lat1, lon1, lat2, lon2):
    """Distance between two lat/lon points in kilometres."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = p2 - p1
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(a))


def fetch_openweather():
    """Current weather + air pollution from OpenWeather.
    Returns one dict (one hourly record, UTC time), or {} if the source is down."""
    base = {"lat": config.LAT, "lon": config.LON, "appid": config.OPENWEATHER_KEY}
    w = _get("https://api.openweathermap.org/data/2.5/weather", {**base, "units": "metric"})
    a = _get("https://api.openweathermap.org/data/2.5/air_pollution", base)
    if w is None and a is None:
        return {}

    rec = {"time": pd.Timestamp.now("UTC").floor("h").tz_localize(None)}
    if w:
        rec["temp_ow"] = w["main"]["temp"]
        rec["humidity_ow"] = w["main"]["humidity"]
        rec["pressure_ow"] = w["main"]["pressure"]
        rec["wind_speed_ow"] = w["wind"]["speed"] * 3.6      # m/s -> km/h
        rec["wind_dir_ow"] = w["wind"].get("deg")
        rec["precip_ow"] = w.get("rain", {}).get("1h", 0.0)  # mm in last hour
    if a:
        c = a["list"][0]["components"]
        rec["pm2_5_ow"] = c["pm2_5"]
        rec["pm10_ow"] = c["pm10"]
        rec["o3_ow"] = c["o3"]
        rec["no2_ow"] = c["no2"]
    return rec


def _station_distance_km(data):
    """Distance from our city to the station in an AQICN feed, or None if unknown."""
    geo = data.get("city", {}).get("geo")
    if not geo or len(geo) < 2:
        return None
    return haversine_km(config.LAT, config.LON, geo[0], geo[1])


def _parse_aqicn(data, distance_km):
    stamp = data.get("time", {}).get("iso")
    try:
        fresh = pd.Timestamp.now("UTC") - pd.Timestamp(stamp) <= pd.Timedelta(hours=MAX_READING_AGE_H)
    except (TypeError, ValueError):     # missing, unreadable or without a timezone
        fresh = False
    if not fresh:
        print(f"AQICN: reading is stale or has no usable time ({stamp!r}); skipping this source.")
        return {}

    iaqi = data.get("iaqi", {})

    def val(name):
        return iaqi.get(name, {}).get("v")

    return {
        "time": pd.Timestamp.now("UTC").floor("h").tz_localize(None),
        "aqi_aqicn": data.get("aqi"),
        "pm2_5_aqicn": val("pm25"),
        "pm10_aqicn": val("pm10"),
        "o3_aqicn": val("o3"),
        "no2_aqicn": val("no2"),
        "station_aqicn": data.get("city", {}).get("name"),
        "station_km_aqicn": round(distance_km, 1),
    }


def search_aqicn_stations(keyword=None):
    """List AQICN stations matching a keyword (default: the city name).
    Returns a list of dicts: uid, name, lat, lon, distance_km (nearest first)."""
    d = _get("https://api.waqi.info/search/",
             {"token": config.AQICN_TOKEN, "keyword": keyword or config.CITY})
    if not d or d.get("status") != "ok":
        return []
    out = []
    for item in d.get("data", []):
        geo = item.get("station", {}).get("geo")
        if not geo or len(geo) < 2:
            continue
        out.append({
            "uid": item.get("uid"),
            "name": item.get("station", {}).get("name"),
            "lat": geo[0], "lon": geo[1],
            "distance_km": round(haversine_km(config.LAT, config.LON, geo[0], geo[1]), 1),
        })
    return sorted(out, key=lambda s: s["distance_km"])


def fetch_aqicn():
    """AQI + pollutants from an AQICN station that is actually near our city.
    1) try the nearest-station feed; accept only if within MAX_STATION_KM
    2) otherwise search by city name and use the nearest station within MAX_STATION_KM
    Returns one dict, or {} if there is no station close enough (or the source is down)."""
    d = _get(f"https://api.waqi.info/feed/geo:{config.LAT};{config.LON}/",
             {"token": config.AQICN_TOKEN})
    if d and d.get("status") == "ok":
        km = _station_distance_km(d["data"])
        if km is not None and km <= MAX_STATION_KM:
            return _parse_aqicn(d["data"], km)
        print(f"AQICN nearest station is {d['data'].get('city', {}).get('name')!r} "
              f"({'unknown' if km is None else round(km)} km away); searching by city name...")

    for s in search_aqicn_stations():
        if s["distance_km"] > MAX_STATION_KM:
            break
        f = _get(f"https://api.waqi.info/feed/@{s['uid']}/", {"token": config.AQICN_TOKEN})
        if f and f.get("status") == "ok":
            return _parse_aqicn(f["data"], s["distance_km"])

    print(f"AQICN: no station within {MAX_STATION_KM} km of {config.CITY}; skipping this source.")
    return {}


def fetch_openmeteo():
    """Weather (incl. UV) and US AQI from Open-Meteo. No API key needed.
    Returns one dict, or {} if both requests failed."""
    w = _get("https://api.open-meteo.com/v1/forecast", {
        "latitude": config.LAT, "longitude": config.LON,
        "current": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,"
                   "wind_direction_10m,uv_index,surface_pressure",
        # hourly rain (sum of the preceding hour), the same quantity the backfill trains on
        "hourly": "precipitation", "past_hours": 1, "forecast_hours": 1,
    })
    a = _get("https://air-quality-api.open-meteo.com/v1/air-quality", {
        "latitude": config.LAT, "longitude": config.LON,
        "current": "us_aqi,pm2_5,pm10",
    })
    if w is None and a is None:
        return {}

    rec = {"time": pd.Timestamp.now("UTC").floor("h").tz_localize(None)}
    if w:
        c = w["current"]
        rec["temp_om"] = c["temperature_2m"]
        rec["humidity_om"] = c["relative_humidity_2m"]
        rain = dict(zip(w["hourly"]["time"], w["hourly"]["precipitation"]))
        rec["precip_om"] = rain.get(rec["time"].strftime("%Y-%m-%dT%H:00"))
        rec["wind_speed_om"] = c["wind_speed_10m"]      # already km/h
        rec["wind_dir_om"] = c["wind_direction_10m"]
        rec["uv_om"] = c["uv_index"]
        rec["pressure_om"] = c["surface_pressure"]
    if a:
        c = a["current"]
        rec["aqi_om"] = c["us_aqi"]
        rec["pm2_5_om"] = c["pm2_5"]
        rec["pm10_om"] = c["pm10"]
    return rec


if __name__ == "__main__":
    print("OpenWeather:", fetch_openweather(), "\n")
    print("AQICN:", fetch_aqicn(), "\n")
    print("Open-Meteo:", fetch_openmeteo(), "\n")
    print("AQICN stations found for", config.CITY, "(nearest first):")
    for s in search_aqicn_stations()[:8]:
        print("  ", s)