import os
import requests
from dotenv import load_dotenv

load_dotenv()

LAT = os.getenv("LAT", "24.8607")
LON = os.getenv("LON", "67.0011")


def check_env():
    names = ["HOPSWORKS_API_KEY", "HOPSWORKS_PROJECT", "OPENWEATHER_KEY",
             "AQICN_TOKEN", "GROQ_API_KEY"]
    for n in names:
        print(f"{n:20}", "OK" if os.getenv(n) else "MISSING")


def check_openweather():
    r = requests.get("https://api.openweathermap.org/data/2.5/weather",
                     params={"lat": LAT, "lon": LON, "units": "metric",
                             "appid": os.getenv("OPENWEATHER_KEY")}, timeout=20)
    if r.ok:
        print("OpenWeather: OK, temp =", r.json()["main"]["temp"], "C")
    else:
        print("OpenWeather: FAILED", r.status_code, r.text[:100])


def check_aqicn():
    r = requests.get(f"https://api.waqi.info/feed/geo:{LAT};{LON}/",
                     params={"token": os.getenv("AQICN_TOKEN")}, timeout=20)
    d = r.json()
    if d.get("status") == "ok":
        print("AQICN: OK, AQI =", d["data"]["aqi"])
    else:
        print("AQICN: FAILED", d)


def check_openmeteo():
    r = requests.get("https://api.open-meteo.com/v1/forecast",
                     params={"latitude": LAT, "longitude": LON,
                             "current": "temperature_2m,uv_index"}, timeout=20)
    if r.ok:
        print("Open-Meteo: OK, temp =", r.json()["current"]["temperature_2m"], "C")
    else:
        print("Open-Meteo: FAILED", r.status_code)


def check_groq():
    from groq import Groq
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    out = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[{"role": "user", "content": "Say OK"}], max_tokens=5)
    print("Groq: OK, reply =", out.choices[0].message.content)


def check_hopsworks():
    import hopsworks
    project = hopsworks.login(api_key_value=os.getenv("HOPSWORKS_API_KEY"),
                              project=os.getenv("HOPSWORKS_PROJECT"))
    print("Hopsworks: OK, project =", project.name)


if __name__ == "__main__":
    check_env()
    for fn in (check_openweather, check_aqicn, check_openmeteo, check_groq, check_hopsworks):
        try:
            fn()
        except Exception as e:
            print(f"{fn.__name__}: FAILED -> {type(e).__name__}: {e}")