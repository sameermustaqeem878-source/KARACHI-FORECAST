import os
from dotenv import load_dotenv

load_dotenv()

LAT = float(os.getenv("LAT") or "24.8607")
LON = float(os.getenv("LON") or "67.0011")
CITY = "Karachi"

OPENWEATHER_KEY = os.getenv("OPENWEATHER_KEY")
AQICN_TOKEN = os.getenv("AQICN_TOKEN")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
HOPSWORKS_API_KEY = os.getenv("HOPSWORKS_API_KEY")
HOPSWORKS_PROJECT = os.getenv("HOPSWORKS_PROJECT")

# The six metrics we forecast 24 hours ahead
METRICS = ["aqi", "temperature", "precipitation", "humidity", "uv_index", "wind_speed"]