"""Dashboard, Alerts and Reports pages."""
import base64
import html
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from PIL import Image

import ui
from src.agents.common import compass, to_local

LEVELS = {"watch": 1, "warning": 2, "danger": 3, "emergency": 4}


def _clean(df):
    df = df.sort_index()
    return df[~df.index.duplicated(keep="last")]


def _spark(series, colour):
    v = series.dropna().tolist()
    if len(v) < 2:
        return ""
    lo, span = min(v), (max(v) - min(v)) or 1
    pts = " ".join(f"{i * 100 / (len(v) - 1):.1f},{28 - (y - lo) / span * 24:.1f}" for i, y in enumerate(v))
    return (f'<svg viewBox="0 0 100 30" width="100%" height="30" preserveAspectRatio="none">'
            f'<polyline points="{pts}" fill="none" stroke="{colour}" stroke-width="2"/></svg>')


def _sky(time, rain):
    if rain >= 0.1:
        return "🌧️", "Rain"
    hour = int(to_local(time, "%H"))
    return ("☀️", "Dry day") if 6 <= hour < 18 else ("🌙", "Dry night")


@st.cache_data(ttl=900, show_spinner=False)
def _cloud_cover():
    """Current cloud cover (%) from Open-Meteo, only for the hero card. None if unavailable."""
    try:
        r = requests.get("https://api.open-meteo.com/v1/forecast", timeout=4,
                         params={"latitude": 24.8607, "longitude": 67.0011, "current": "cloud_cover"})
        return r.json()["current"]["cloud_cover"]
    except (requests.RequestException, KeyError, ValueError):
        return None


@st.fragment(run_every=15)  # redraws only this card, so the clock stays right
def _hero_card(back, icon, sky, temperature):
    utc = pd.Timestamp.now("UTC").tz_localize(None)
    clock = to_local(utc, "%I:%M %p").lstrip("0")
    st.markdown(f'<div class="now" style="background:{back};border:1px solid #31508f;padding:22px 28px;aspect-ratio:3/1;'
                f'text-shadow:0 1px 6px rgba(0,0,0,.6)">'
                f'<div>📍 Karachi, Pakistan</div><b>{icon} {temperature:.0f}°C</b>'
                f'<div style="font-size:24px;font-weight:700">{sky}</div>'
                f'<div style="font-size:18px">{to_local(utc, "%a, %d %b %Y")} · {clock}</div></div>', unsafe_allow_html=True)


def status(fc):
    if fc is None or fc.empty:
        st.info("No forecast data yet.")
        return
    until = pd.Timestamp(_clean(fc)["data_until"].iloc[-1])
    fresh = pd.Timestamp.now("UTC").tz_localize(None) - until <= pd.Timedelta(hours=3)
    (st.success if fresh else st.warning)(
        f"{'Data is current' if fresh else 'Data is old'}. Last data {to_local(until, '%d %b, %H:%M')}")


def _alert_row(colour, icon, title, detail, badge=""):
    pill = (f'<span style="background:{colour}33;color:#fff;border-radius:10px;padding:2px 10px;font-size:13px;'
            f'white-space:nowrap">{badge}</span>') if badge else ""
    st.markdown(f'<div class="card" style="display:flex;gap:14px;align-items:center;border-left:4px solid {colour};'
                f'padding:12px 14px;margin-bottom:8px">'
                f'<span style="flex:none;width:34px;height:34px;border-radius:50%;background:{colour};color:#0b1224;'
                f'display:flex;align-items:center;justify-content:center;font-weight:800;font-size:19px">{icon}</span>'
                f'<div style="flex:1"><b>{title}</b><br><small>{detail}</small></div>{pill}</div>', unsafe_allow_html=True)


def _alert_cards(state):
    active = sorted(state.get("active_alerts", {}).values(), key=lambda a: -LEVELS.get(a["level"], 0))
    for a in active:
        rank = LEVELS.get(a["level"], 0)
        colour, icon = ("#ef5b5b", "!") if rank >= 3 else ("#f59a3d", "!") if (
            rank == 2 or a.get("metric") == "aqi") else ("#4d9fff", "i")
        name, unit = {"aqi": ("AQI ", ""), "temperature": ("Temp ", "°C"), "precipitation": ("Rain ", " mm"),
                      "rain_probability": ("Chance ", "%"), "humidity": ("Humidity ", "%"),
                      "uv_index": ("UV ", ""), "wind_speed": ("Wind ", " km/h")}.get(a.get("metric"), ("Peak ", ""))
        when = f'{to_local(a["first"], "%a %I:%M %p")} to {to_local(a["last"], "%a %I:%M %p")}'
        if a.get("peak_time"):
            when = f'Peak {to_local(a["peak_time"], "%I:%M %p")}, {when}'
        _alert_row(colour, icon, f'{html.escape(str(a["label"]))} ({a["level"]})', when, f'{name}{a["peak"]:g}{unit}')
    if all(LEVELS.get(a["level"], 0) < 2 for a in active):
        _alert_row("#35c977", "✓", "Weather conditions stable", "No severe warnings at the moment.")
    return active


ALERT_CSS = """<style>
.ahead{display:flex;align-items:center;gap:18px;padding:18px 24px;border-radius:18px;min-height:110px;margin-bottom:6px}
.ahead h2{margin:0;padding:0;font-size:36px}
.abox{border:1px solid #2b3d6b;border-left:4px solid var(--c);border-radius:18px;margin-bottom:20px;background:#111a33;box-shadow:-4px 0 18px -6px var(--c)}
.atop{display:flex;flex-wrap:wrap;align-items:center;gap:20px;padding:18px 24px;border-bottom:1px solid #2b3d6b}
.aico{width:64px;height:64px;border-radius:50%;background:#1a2c5a;display:flex;align-items:center;justify-content:center;font-size:30px}
.abadge{border-radius:14px;padding:8px 18px;font-weight:700;white-space:nowrap;background:color-mix(in srgb,var(--c) 28%,#111a33)}
.abody{display:flex;flex-wrap:wrap;gap:18px;padding:16px}
.atile,.atodo{background:#16213f;border:1px solid #2b3d6b;border-radius:14px;padding:16px 20px}
.atile{flex:1 1 240px}
.atodo{flex:3 1 380px;line-height:1.5}
.atodo p{margin:8px 0 0}
</style>"""


def _describe(a):
    """Icon, accent colour, value badge and time line for one alert."""
    metric = a.get("metric")
    icon, name, unit = {"aqi": ("💨", "AQI ", ""), "temperature": ("🌡️", "Temp ", "°C"),
                        "precipitation": ("🌧️", "Rain ", " mm"), "rain_probability": ("🌦️", "Chance ", "%"),
                        "humidity": ("💧", "Humidity ", "%"), "uv_index": ("☀️", "UV ", ""),
                        "wind_speed": ("🌬️", "Wind ", " km/h")}.get(metric, ("⚠️", "Peak ", ""))
    rank = LEVELS.get(a["level"], 0)
    colour = "#ef5b5b" if rank >= 3 else "#f5a623" if rank == 2 or metric == "aqi" else "#2f8fff"
    when = f'{to_local(a["first"], "%a %I:%M %p")} to {to_local(a["last"], "%a %I:%M %p")}'
    if a.get("peak_time"):
        when = f'Peak {to_local(a["peak_time"], "%I:%M %p")}, {when}'
    return icon, colour, f'{name}{a["peak"]:g}{unit}', when


def alerts(state):
    st.markdown(ALERT_CSS, unsafe_allow_html=True)
    photo = Path(__file__).parent / "assets" / "hero.jpg"
    back = "#16244a"
    if photo.exists():
        data = base64.b64encode(photo.read_bytes()).decode()
        back = (f"linear-gradient(90deg,#0d1530 58%,rgba(13,21,48,0) 76%),"
                f"url(data:image/jpeg;base64,{data}) right center/auto 100% no-repeat,#0d1530")
    head, more = st.columns([6, 1], vertical_alignment="center")
    head.markdown(f'<div class="ahead" style="background:{back}"><span style="font-size:44px">🔔</span><h2>Alerts</h2>'
                  f'<span style="border-left:1px solid #5a6a99;padding-left:18px">Stay informed about weather conditions '
                  f'and important updates</span></div>', unsafe_allow_html=True)
    more.button("View All →", on_click=st.session_state.__setitem__, args=("view", "📈 Forecast details"))

    active = sorted(state.get("active_alerts", {}).values(), key=lambda a: -LEVELS.get(a["level"], 0))
    if not active:
        st.success("No active alerts for the next 24 hours.")
    for a in active:
        icon, colour, badge, when = _describe(a)
        title = f'{html.escape(str(a["label"]))} ({a["level"]})'
        todo = "".join(
            f'<p>{who_icon} <b style="color:{c}">{who}:</b> {html.escape(str(a.get("texts", {}).get(key, "")))}</p>'
            for key, who_icon, who, c in (("public", "👥", "General public", "#4ade80"),
                                          ("sensitive_groups", "🧑‍🤝‍🧑", "Sensitive groups", "#fbbf24"),
                                          ("outdoor_workers", "👷", "Outdoor workers", "#fb923c")))
        st.markdown(
            f'<div class="abox" style="--c:{colour}"><div class="atop"><div class="aico">{icon}</div>'
            f'<div style="flex:1;border-left:1px solid #3a4a75;padding-left:20px"><b style="font-size:22px">{title}</b>'
            f'<br><span style="opacity:.8">🕒 {when}</span></div><span class="abadge">⚠️ {badge}</span></div>'
            f'<div class="abody"><div class="atile"><b style="font-size:18px">{icon} {title}</b><br>'
            f'<span style="opacity:.8">{when}</span><br><br><span class="abadge">{badge}</span></div>'
            f'<div class="atodo"><b>ℹ️ What to do:</b>{todo}</div></div></div>', unsafe_allow_html=True)


def reports(rows):
    if rows is None or rows.empty:
        st.info("No weather report yet.")
        return
    for i, (_, r) in enumerate(rows.iloc[::-1].head(5).iterrows()):
        with st.expander(f"{to_local(r['time'], '%d %b, %H:%M')}: {r['headline']}", expanded=i == 0):
            st.write(str(r["body"]))
            st.download_button("Download report", f"{r['headline']}\n\n{r['body']}",
                               file_name=f"karachi-report-{i + 1}.txt", key=f"dl{i}")


def home(fc, feats, state, rows):
    if fc is None or fc.empty:
        st.info("No forecast yet. It appears after the first hourly run of the agents.")
        return
    fc = _clean(fc).tail(24)
    now = fc.iloc[0]
    if feats is not None and not feats.empty:
        now = _clean(feats).iloc[-1]
    icon, sky = _sky(fc.index[0], now["precipitation"])
    photo = Path(__file__).parent / "assets" / "hero.jpg"
    back = "linear-gradient(120deg,#16244a,#4a3d70 65%,#b9705a)"
    if photo.exists():  # photo on the right, fading into the dark left side where the text sits
        data = base64.b64encode(photo.read_bytes()).decode()
        size = "cover" if Image.open(photo).width >= 1200 else "auto 100%"
        back = (f"linear-gradient(90deg,rgba(8,14,38,.82),rgba(8,14,38,.45) 30%,rgba(8,14,38,0) 52%),"
                f"url(data:image/jpeg;base64,{data}) right center/{size} no-repeat,#14213f")
    cloud = _cloud_cover()
    if sky != "Rain" and cloud is not None:
        day = sky == "Dry day"
        icon, sky = (("☀️" if day else "🌙", "Clear") if cloud < 25 else
                     ("⛅" if day else "☁️", "Partly cloudy") if cloud < 70 else ("☁️", "Cloudy"))
    _hero_card(back, icon, sky, now["temperature"])

    peak = fc["aqi"].max()
    uv = fc["uv_index"].max()
    uv_name = "Low" if uv < 3 else "Moderate" if uv < 6 else "High" if uv < 8 else "Very high"
    cards = [
        ("🍃 AQI (peak)", f"{peak:.0f}", ui.band(peak)[1], "aqi", ui.band(peak)[2]),
        ("🌡️ Temperature", f"{fc['temperature'].max():.0f}°C", f"Low {fc['temperature'].min():.0f}°C", "temperature", "#8b7cf6"),
        ("🌧️ Rain", f"{fc['precipitation'].sum():.1f} mm", f"Chance {fc['rain_probability'].max():.0f}%", "precipitation", "#3db8f5"),
        ("💧 Humidity", f"{fc['humidity'].mean():.0f}%", "Average", "humidity", "#2fd0c0"),
        ("☀️ UV index", f"{uv:.1f}", uv_name, "uv_index", "#f5a623"),
        ("💨 Wind", f"{fc['wind_speed'].max():.0f} km/h", f"From {compass(int(fc['wind_direction'].iloc[0]))}"
         if pd.notna(fc["wind_direction"].iloc[0]) else "", "wind_speed", "#8fa2ff"),
    ]
    st.markdown('<div class="grid">' + "".join(
        f'<div class="card" style="--c:{c}">{t}<b>{v}</b><small>{n}</small>{_spark(fc[col], c)}</div>'
        for t, v, n, col, c in cards) + "</div>", unsafe_allow_html=True)

    ui.hero(fc, to_local)
    with st.container():
        st.markdown("#### 24-hour forecast")
        options = {"AQI": "aqi", "Temperature": "temperature", "Rain": "precipitation", "Humidity": "humidity",
                   "Wind speed": "wind_speed", "UV index": "uv_index", "Wind direction": "wind_direction"}
        choice = st.radio("Metric", list(options), horizontal=True, label_visibility="collapsed")
        col = options[choice]
        x = [to_local(t, "%a %I %p") for t in fc.index]
        if col == "precipitation":
            trace = go.Bar(x=x, y=fc[col], marker_color="#3db8f5")
        elif col == "wind_direction":  # markers only: 359 to 1 degrees is not a big jump
            trace = go.Scatter(x=x, y=fc[col], mode="markers", marker=dict(color="#4d9fff", size=9))
        else:
            text = [f"{v:.0f}" if i % 3 == 0 and pd.notna(v) else "" for i, v in enumerate(fc[col])]
            trace = go.Scatter(x=x, y=fc[col], mode="lines+markers+text", text=text, textposition="top center",
                               line=dict(color="#4d9fff", width=3, shape="spline"))
        fig = go.Figure(trace)
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=20, b=70))
        fig.update_xaxes(tickangle=-45, automargin=True)
        if col == "precipitation":
            fig.update_yaxes(range=[0, max(1, fc[col].max() * 1.2)])
        elif col == "wind_direction":
            fig.update_yaxes(range=[0, 360], tickvals=[0, 90, 180, 270, 360], ticktext=["N", "E", "S", "W", "N"])
        st.plotly_chart(ui.style_chart(fig), use_container_width=True, config={"displayModeBar": False, "scrollZoom": False})
    with st.container():
        head, more = st.columns([5, 1])
        head.markdown("#### Alerts")
        more.button("View All →", type="tertiary", on_click=st.session_state.__setitem__, args=("view", "🔔 Alerts"))
        _alert_cards(state)
        if rows is not None and not rows.empty:
            r = rows.iloc[-1]
            st.markdown(f'<div class="card"><small>Latest weather report</small><br><b>{html.escape(str(r["headline"]))}</b>'
                        f'<br><small>{html.escape(str(r["body"])[:160])}…</small></div>', unsafe_allow_html=True)