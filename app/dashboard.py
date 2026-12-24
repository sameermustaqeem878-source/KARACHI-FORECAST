"""Dashboard, Alerts and Reports pages."""
import base64
import html
from pathlib import Path

import numpy as np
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
.ahead{display:flex;align-items:center;gap:18px;padding:8px 0}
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
    head, more = st.columns([7, 1], vertical_alignment="center")
    head.markdown(f'<div class="ahead"><h2>Alerts</h2>'
                  f'<span style="border-left:1px solid #5a6a99;padding-left:18px">Stay informed about weather conditions '
                  f'and important updates</span></div>', unsafe_allow_html=True)
    more.button("View All →", width="stretch", on_click=st.session_state.__setitem__, args=("view", "📈 Forecast details"))
    st.markdown('<div style="height:22px"></div>', unsafe_allow_html=True)  # space between header and first card

    active = sorted(state.get("active_alerts", {}).values(), key=lambda a: -LEVELS.get(a["level"], 0))
    if not active:
        st.success("No active alerts for the next 24 hours.")
    for a in active:
        icon, colour, badge, when = _describe(a)
        title = f'{html.escape(str(a["label"]))} ({a["level"]})'
        todo = "".join(
            f'<p><b style="color:{c}">{who}:</b> {html.escape(str(a.get("texts", {}).get(key, "")))}</p>'
            for key, who, c in (("public", "General public", "#4ade80"),
                                ("sensitive_groups", "Sensitive groups", "#fbbf24"),
                                ("outdoor_workers", "Outdoor workers", "#fb923c")))
        st.markdown(
            f'<div class="abox" style="--c:{colour}"><div class="atop">'
            f'<div style="flex:1"><b style="font-size:22px">{title}</b>'
            f'<br><span style="opacity:.8">{when}</span></div><span class="abadge">{badge}</span></div>'
            f'<div class="abody"><div class="atile"><b style="font-size:18px">{title}</b><br>'
            f'<span style="opacity:.8">{when}</span><br><br><span class="abadge">{badge}</span></div>'
            f'<div class="atodo"><b>What to do:</b>{todo}</div></div></div>', unsafe_allow_html=True)


def _svg(name, colour="currentColor", size=18):
    paths = {
        "cal": '<rect x="4" y="5" width="16" height="15" rx="2"/><path d="M4 10h16M9 3v4M15 3v4"/>',
        "doc": '<path d="M7 3h7l4 4v14H7z"/><path d="M14 3v4h4M10 12h5M10 16h5"/>',
        "pin": '<path d="M12 21s7-6.2 7-11a7 7 0 1 0-14 0c0 4.8 7 11 7 11z"/><circle cx="12" cy="10" r="2.5"/>',
        "down": '<path d="M12 4v11M7 11l5 5 5-5M5 20h14"/>',
        "therm": '<path d="M10 14.5V5a2 2 0 1 1 4 0v9.5a4 4 0 1 1-4 0z"/>',
        "drop": '<path d="M12 3s6 6.5 6 11a6 6 0 0 1-12 0c0-4.5 6-11 6-11z" fill="currentColor"/>',
        "sun": '<circle cx="12" cy="12" r="4" fill="currentColor"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3M5 5l2 2M17 17l2 2M19 5l-2 2M7 17l-2 2"/>',
        "wind": '<path d="M3 8h11a3 3 0 1 0-3-3M3 12h16a3 3 0 1 1-3 3M3 16h8"/>',
        "umb": '<path d="M3 12a9 9 0 0 1 18 0zM12 12v6a2 2 0 0 0 4 0"/>',
        "cloud": '<path d="M7 18a4 4 0 0 1-.5-7.97A6 6 0 0 1 18 9a4.5 4.5 0 0 1-.5 9H7z" fill="currentColor"/>',
        "chev": '<path d="M6 9l6 6 6-6"/>',
        "warn": '<path d="M12 3l10 18H2z"/><path d="M12 10v5M12 18v.5"/>',
        "moon": '<path d="M21 14.5A8.5 8.5 0 1 1 9.5 3a7 7 0 0 0 11.5 11.5z" fill="currentColor"/>',
        "leaf": '<path d="M5 19c0-8 5-13 14-14 0 9-5 14-13 14z"/><path d="M5 19l7-7"/>',
        "compass": '<circle cx="12" cy="12" r="9"/><path d="M15.5 8.5l-2 5-5 2 2-5z"/>',
    }
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{colour}" stroke-width="1.8" '
            f'stroke-linecap="round" stroke-linejoin="round" style="flex:none;vertical-align:middle">{paths[name]}</svg>')


def _big_icon(label):
    sun = ('<g stroke="#ffb12e" stroke-width="3" stroke-linecap="round"><path d="M62 4v5M86 14l-3 3M94 36h-5M38 14l3 3"/></g>'
           '<circle cx="62" cy="34" r="19" fill="#ffb12e"/>')
    full_sun = ('<g stroke="#ffb12e" stroke-width="4" stroke-linecap="round"><path d="M50 8v9M50 83v9M8 50h9M83 50h9M20 20l6 6M74 74l6 6M80 20l-6 6M26 74l-6 6"/></g>'
                '<circle cx="50" cy="50" r="22" fill="#ffb12e"/>')
    cloud = ('<path d="M24 78c-12 0-21-6-21-16s9-16 20-16c3-11 12-18 24-18 13 0 23 9 24 21 9 1 14 7 14 14 0 9-7 15-16 15z" '
             'fill="#e4efff"/><path d="M24 78c-12 0-21-6-21-16s9-16 20-16" fill="none" stroke="#9cc4ff" stroke-width="2"/>')
    moon = '<path d="M80 62A32 32 0 1 1 46 18a26 26 0 0 0 34 44z" fill="#cfd8ff"/>'
    drops = '<g stroke="#4da3ff" stroke-width="4" stroke-linecap="round"><path d="M30 86l-4 10M48 86l-4 10M66 86l-4 10"/></g>'
    body = {"Clear": full_sun, "Partly cloudy": sun + cloud, "Cloudy": cloud, "Rain": cloud + drops}.get(label, moon if "night" in label else sun)
    if "night" in label.lower():
        body = moon
    return f'<svg width="92" height="82" viewBox="0 0 100 100">{body}</svg>'


def _report_css():
    bg = Path(__file__).parent / "assets" / "report_bg.jpg"
    img = ""
    if bg.exists():
        img = f'url(data:image/jpeg;base64,{base64.b64encode(bg.read_bytes()).decode()}) right bottom/auto 82% no-repeat,'
    return """<style>
.rp-head{display:flex;align-items:center;gap:18px;padding:8px 0}
.rp-head h2{margin:0;padding:0;font-size:36px}
.rp-head .sub{border-left:1px solid #5a6a99;padding-left:18px}
.st-key-period [data-testid="stSelectbox"]>div:last-of-type{position:relative}
.st-key-period [data-testid="stSelectbox"]>div:last-of-type>div{background-color:#111c3a;border-color:#2b3d6b;border-radius:12px;padding-left:34px}
.st-key-period [data-testid="stSelectbox"]>div:last-of-type::before{content:"";position:absolute;left:12px;top:50%;margin-top:-10px;width:20px;height:20px;z-index:2;pointer-events:none;
 background:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='20' height='20' viewBox='0 0 24 24' fill='none' stroke='%239cc4ff' stroke-width='1.8' stroke-linecap='round'><rect x='4' y='5' width='16' height='15' rx='2'/><path d='M4 10h16M9 3v4M15 3v4'/></svg>") no-repeat}
.st-key-featured{position:relative;border:1px solid #2b3d6b;border-left:4px solid #2f6df6;border-radius:18px;padding:14px 26px 14px;margin:6px 0 14px;
 background:linear-gradient(180deg,#0e1a38 12%,rgba(14,26,56,0) 50%),linear-gradient(90deg,#0e1a38 62%,rgba(14,26,56,.7) 76%,rgba(14,26,56,0) 92%),""" + img + """#0e1a38;box-shadow:-6px 0 22px -10px #2f6df6;overflow:hidden}
.st-key-featured [data-testid="stColumn"]:nth-child(2){border-left:1px solid #2b3d6b;padding-left:26px}
.st-key-featured button{background:#122049;border:1px solid #2b3d6b;border-radius:10px;color:#e8eefc;padding:4px 16px 4px 38px;margin-top:16px;background-image:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='18' height='18' viewBox='0 0 24 24' fill='none' stroke='%239cc4ff' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'><path d='M12 4v11M7 11l5 5 5-5M5 20h14'/></svg>");background-repeat:no-repeat;background-position:13px center}
.st-key-featured [data-testid="stVerticalBlock"]{gap:.3rem}
.rp-top{display:flex;align-items:center;gap:12px;font-size:14px}
.rp-tag{display:inline-flex;align-items:center;gap:7px;border-radius:9px;padding:3px 12px;font-size:12.5px;white-space:nowrap}
.rp-alert{position:absolute;top:16px;right:22px;background:#f4a98c;color:#3b1405;border-radius:12px;padding:7px 16px;font-weight:700;font-size:14px;
 display:flex;align-items:center;gap:8px;z-index:2}
.rp-now{text-align:center;margin-top:2px;line-height:1.35}.rp-now b{display:block;font-size:42px;line-height:1.05}
.rp-hl{display:grid;grid-template-columns:24px auto 1fr;gap:9px 10px;align-items:center;font-size:14.5px}
.rp-hl .k{color:#7db4ff}
.rp-row{border:1px solid #2b3d6b;border-radius:14px;background:#0d1730;margin-bottom:10px;position:relative}
.rp-row summary{list-style:none;cursor:pointer;padding:14px 56px 14px 20px;display:block}
.rp-row summary::-webkit-details-marker{display:none}
.rp-row .chev{position:absolute;right:22px;top:50%;margin-top:-9px;color:#cfd8f3;transition:transform .2s}
.rp-row[open] .chev{transform:rotate(180deg)}
.rp-row .txt{display:flex;gap:12px;align-items:flex-start;margin-top:8px;color:#cfd8f3;font-size:13.5px;line-height:1.55}
.rp-row .clamp{display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
.rp-row[open] .clamp{-webkit-line-clamp:unset;display:block}
</style>"""


TAGS = [("#0f3a2c", "#43e0a0"), ("#1a2f66", "#7db4ff"), ("#34255f", "#c1a2ff"), ("#0f3a2c", "#43e0a0")]


def _tag_html(kind, i=0):
    bg, fg = ("#16305e", "#9cc4ff") if i < 0 else TAGS[i % len(TAGS)]
    label = "Alert update" if str(kind) == "new_alert" else "Karachi Weather Forecast"
    return f'<span class="rp-tag" style="background:{bg};color:{fg};border:1px solid {fg}55">{_svg("cloud", fg, 15)}{label}</span>'


def _summary(body, sentences=2, limit=240):
    """The first sentences of a report, so the featured card stays short; the full text is in the download."""
    import re
    text = " ".join(str(body).split())
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)
    short = " ".join(parts[:sentences])
    if len(short) > limit:
        short = short[:limit].rsplit(" ", 1)[0] + "…"
    elif len(parts) > sentences:
        short += " …"
    return short


def _row_icon(text):
    t = str(text).lower()
    if "uv" in t:
        return _svg("sun", "#ffb12e", 22)
    if "air quality" in t or "aqi" in t or "wind" in t:
        return _svg("wind", "#4da3ff", 22)
    if "rain" in t or "drizzle" in t:
        return _svg("umb", "#4da3ff", 22)
    return _svg("sun", "#ffb12e", 22)


def _condition(time, rain):
    icon, label = _sky(pd.Timestamp.now("UTC").tz_localize(None), rain)   # real Karachi time decides day or night
    cloud = _cloud_cover()
    if label != "Rain" and cloud is not None:
        day = label == "Dry day"
        label = ("Clear" if cloud < 25 else "Partly cloudy" if cloud < 70 else "Cloudy") if day else (
            "Clear night" if cloud < 25 else "Cloudy night")
    elif label == "Dry night":
        label = "Clear night"
    elif label == "Dry day":
        label = "Clear"
    return icon, label


def reports(rows, fc=None, state=None):
    st.markdown(_report_css(), unsafe_allow_html=True)
    head, pick = st.columns([5, 1.4], vertical_alignment="center")
    head.markdown(f'<div class="rp-head"><h2>Reports</h2>'
                  f'<span class="sub">Weather &amp; air quality insights for your city</span></div>', unsafe_allow_html=True)
    span = pick.selectbox("Period", ["Latest 24h", "Last 7 days", "All"], label_visibility="collapsed", key="period")
    st.markdown('<div style="height:20px"></div>', unsafe_allow_html=True)   # space between heading and first card
    if rows is None or rows.empty:
        st.info("No weather report yet.")
        return
    rows = rows.copy()
    rows["_t"] = pd.to_datetime(rows["time"])
    if span != "All":
        rows = rows[rows["_t"] >= rows["_t"].max() - pd.Timedelta(hours=24 if span == "Latest 24h" else 168)]
    rows = rows.sort_values("_t", ascending=False)
    first = rows.iloc[0]
    when = lambda t: html.escape(to_local(t, "%d %b, %H:%M"))

    aqi_alert = bool(state) and any(a.get("metric") == "aqi" for a in state.get("active_alerts", {}).values())
    with st.container(key="featured"):
        if aqi_alert:
            st.markdown(f'<div class="rp-alert">{_svg("warn", "#3b1405", 17)}Air Quality Alert</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="rp-top">{_svg("cal", "#9cc4ff", 18)}<b>{when(first["time"])}</b>{_tag_html(first["trigger_type"], 1)}</div>',
                    unsafe_allow_html=True)
        if fc is not None and not fc.empty:
            f = _clean(fc).tail(24)
            _, label = _condition(f.index[0], f["precipitation"].iloc[0])
            wd, peak, uv = f["wind_direction"].iloc[0], f["aqi"].max(), f["uv_index"].max()
            uv_name, uv_col = (("Low", "#4ade80") if uv < 3 else ("Moderate", "#ffd34d") if uv < 6 else
                               ("High", "#fb923c") if uv < 8 else ("Very high", "#ef5b5b"))
            wind = f'{f["wind_speed"].iloc[0]:.0f} km/h' + (f" ({compass(int(wd))})" if pd.notna(wd) else "")
            left_col, right_col = st.columns([2, 5])
            left_col.markdown(f'<div class="rp-now">{_big_icon(label)}<b>{f["temperature"].iloc[0]:.0f}°C</b>{label}<br>'
                              f'<small style="opacity:.8">{_svg("pin", "#cfd8f3", 15)} Karachi, Pakistan</small></div>', unsafe_allow_html=True)
            left_col.download_button("Download Full Report", f"{first['headline']}\n\n{first['body']}",
                                     file_name="karachi-weather-report.txt", key="dl-main")
            right_col.markdown(
                f'<b style="font-size:19px">Key Highlights</b><div class="rp-hl" style="margin-top:10px">'
                f'{_svg("therm", "#ef5b5b", 20)}<span class="k">Temperature:</span><span>{f["temperature"].iloc[0]:.0f}°C '
                f'(L: {f["temperature"].min():.0f}°C, H: {f["temperature"].max():.0f}°C)</span>'
                f'{_svg("drop", "#3db8f5", 20)}<span class="k">Humidity:</span><span>{f["humidity"].mean():.0f}% '
                f'&nbsp;|&nbsp; Wind: {wind}</span>'
                f'{_svg("sun", "#ffb12e", 20)}<span class="k">UV Index:</span><span>{uv:.1f} <span style="color:{uv_col}">({uv_name})</span>'
                f' &nbsp;|&nbsp; AQI: {peak:.0f} ({ui.band(peak)[1]})</span></div>'
                f'<p style="margin:16px 0 0;font-size:14px;line-height:1.6;max-width:430px;color:#e1e8fa">'
                f'{html.escape(_summary(first["body"]))}</p>', unsafe_allow_html=True)
        else:
            st.markdown(f'<p>{html.escape(str(first["body"]))}</p>', unsafe_allow_html=True)
            st.download_button("Download Full Report", f"{first['headline']}\n\n{first['body']}",
                               file_name="karachi-weather-report.txt", key="dl-main")

    for i, (_, r) in enumerate(rows.iloc[1:11].iterrows()):
        body = html.escape(str(r["body"])).replace("\n\n", " ")
        st.markdown(f'<details class="rp-row"><summary><div style="display:flex;align-items:center;gap:12px;font-size:14px">'
                    f'{_svg("cal", "#9cc4ff", 18)}<b>{when(r["time"])}</b>{_tag_html(r["trigger_type"], i)}</div>'
                    f'<div class="txt">{_row_icon(r["body"])}<div class="clamp">{body}</div></div>'
                    f'<span class="chev">{_svg("chev", size=18)}</span></summary></details>', unsafe_allow_html=True)


def _current_cards(fc, now, trend):
    """The six cards for the latest measured hour (not the forecast), with the last 24 measured hours as the trend line."""
    aqi, uv = now["aqi"], now["uv_index"]
    uv_name = "Low" if uv < 3 else "Moderate" if uv < 6 else "High" if uv < 8 else "Very high"
    if "wind_direction" in now.index and pd.notna(now["wind_direction"]):
        wd = float(now["wind_direction"])
    elif {"wind_sin", "wind_cos"} <= set(now.index):
        wd = float(np.rad2deg(np.arctan2(now["wind_sin"], now["wind_cos"])) % 360)
    else:
        wd = fc["wind_direction"].iloc[0]
    cards = [
        ("🍃 AQI", f"{aqi:.0f}", ui.band(aqi)[1], "aqi", ui.band(aqi)[2]),
        ("🌡️ Temperature", f"{now['temperature']:.0f}°C", "Right now", "temperature", "#8b7cf6"),
        ("🌧️ Rain", f"{now['precipitation']:.1f} mm", "Last hour", "precipitation", "#3db8f5"),
        ("💧 Humidity", f"{now['humidity']:.0f}%", "Right now", "humidity", "#2fd0c0"),
        ("☀️ UV index", f"{uv:.1f}", uv_name, "uv_index", "#f5a623"),
        ("💨 Wind", f"{now['wind_speed']:.0f} km/h", f"From {compass(int(wd))}" if pd.notna(wd) else "", "wind_speed", "#8fa2ff"),
    ]
    st.markdown(f'<div style="font-size:13px;color:#9fb0d6;margin:2px 0 8px">Current readings · measured at '
                f'{to_local(trend.index[-1], "%I:%M %p").lstrip("0")}</div>'
                '<div class="grid">' + "".join(
                    f'<div class="card" style="--c:{c}">{t}<b>{v}</b><small>{n}</small>{_spark(trend[col], c)}</div>'
                    for t, v, n, col, c in cards) + "</div>", unsafe_allow_html=True)


def metric_cards(fc, now=None, trend=None):
    """Six summary cards with a small trend line each (AQI, temperature, rain, humidity, UV, wind).

    With `now` (latest measured row) and `trend` they show current readings; otherwise a summary of the forecast."""
    if now is not None and trend is not None and not trend.empty:
        return _current_cards(fc, now, trend)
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


HEAD_CSS = """<style>
.pg-head{display:flex;align-items:center;flex-wrap:wrap;gap:8px 18px;padding:8px 0 4px}
.pg-head h2{margin:0;padding:0;font-size:36px}
.pg-head .sub{border-left:1px solid #5a6a99;padding-left:18px;color:#d6def5}
.rcard2{border:1px solid #2b3d6b;border-left:4px solid #2f6df6;border-radius:18px;padding:20px 26px;margin:6px 0 18px;
 background:linear-gradient(120deg,#0e1a38,#121f45);box-shadow:-6px 0 22px -12px #2f6df6}
.rcard2 h3{margin:0 0 10px;font-size:23px}
.rcard2 p{margin:8px 0;line-height:1.65;color:#e1e8fa;max-width:900px}
.rcard2 .foot{margin-top:14px;font-size:12.5px;color:#9fb0d6;border-top:1px solid #2b3d6b;padding-top:10px}
.sec{font-size:22px;font-weight:700;margin:26px 0 10px;font-family:'Bricolage Grotesque',sans-serif;color:#fff}
</style>"""


def page_head(title, sub):
    st.markdown(HEAD_CSS + f'<div class="pg-head"><h2>{html.escape(title)}</h2><span class="sub">{sub}</span></div>',
                unsafe_allow_html=True)


def section(title):
    st.markdown(f'<div class="sec">{html.escape(title)}</div>', unsafe_allow_html=True)


def report_card(r):
    paras = "".join(f"<p>{html.escape(p)}</p>" for p in str(r["body"]).split("\n\n") if p.strip())
    st.markdown(f'<div class="rcard2"><h3>{html.escape(str(r["headline"]))}</h3>{paras}</div>', unsafe_allow_html=True)


LOG_CSS = """<style>
.lgwrap{border:1px solid #2b3d6b;border-radius:16px;overflow:auto;max-height:470px;background:#0d1730;margin-bottom:6px}
.lg{width:100%;border-collapse:collapse;font-size:13.5px}
.lg th{position:sticky;top:0;background:#16244a;text-align:left;padding:11px 16px;font-weight:600;color:#cfd8f3;white-space:nowrap}
.lg td{padding:11px 16px;border-top:1px solid #1d2b50;color:#dfe6fa;vertical-align:top}
.lg tr:hover td{background:#111d3d}
.lg .t{white-space:nowrap;color:#b6c2e0}
.lg .dim{color:#9fb0d6}
.bd{display:inline-block;border-radius:8px;padding:2px 10px;font-size:12px;font-weight:600;white-space:nowrap}
.bd.ok{background:#0f3a2c;color:#43e0a0}.bd.bad{background:#4a1d24;color:#ff8a94}.bd.skip{background:#27304d;color:#b3bedb}
.bd.info{background:#1a2f66;color:#8fbcff}.bd.warn{background:#4a3a12;color:#ffd34d}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:10px}
.dot.ok{background:#43e0a0}.dot.bad{background:#ff6b78}.dot.skip{background:#7d8bb0}.dot.info{background:#5aa2ff}.dot.warn{background:#ffc83d}
</style>"""


def _kind(word):
    w = str(word).lower().replace(" ", "_")
    if any(x in w for x in ("crash", "fail", "error", "denied")):
        return "bad"
    if any(x in w for x in ("skip", "no_", "not_", "none", "empty", "disabled")):
        return "skip"
    if any(x in w for x in ("up_to_date", "unchanged", "kept", "same", "finished", "start")):
        return "info"
    if any(x in w for x in ("warn", "watch", "retry")):
        return "warn"
    return "ok"


STATUS_TEXT = {"ok": "Success", "bad": "Failed", "skip": "Skipped", "info": "Info", "warn": "Warning"}


def _pretty(word):
    return str(word).replace("_", " ").strip().capitalize()


def _table(headers, rows, empty_text):
    if not rows:
        st.info(empty_text)
        return
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td{(' class=' + c) if c else ''}>{v}</td>" for v, c in r) + "</tr>" for r in rows)
    st.markdown(f'<div class="lgwrap"><table class="lg"><tr>{head}</tr>{body}</table></div>', unsafe_allow_html=True)


def _short(text, n=140):
    text = " ".join(str(text).split())
    return html.escape(text[:n] + ("…" if len(text) > n else ""))


def agent_logs(state, alerts, act, calls):
    page_head("Agent logs", "What the agents did and decided, newest first")
    st.markdown(LOG_CSS, unsafe_allow_html=True)
    ok = state.get("last_results", {})
    result, kind = (("All agents ok", "#43e0a0") if ok and all(ok.values()) else ("Some failed", "#ff6b78") if ok else ("-", "#8fa2ff"))
    last = to_local(state["last_run"], "%d %b, %H:%M") if state.get("last_run") else "-"
    cards = [("Agent runs so far", str(int(state.get("run_count", 0) or 0)), "since the project started", "#4d9fff"),
             ("Last run (Karachi)", last, "most recent hourly run", "#8b7cf6"),
             ("Last run result", result, "", kind)]
    st.markdown('<div class="grid" style="margin-top:14px">' + "".join(
        f'<div class="card" style="--c:{c}">{t}<b style="font-size:26px">{v}</b><small>{n}</small></div>' for t, v, n, c in cards)
        + "</div>", unsafe_allow_html=True)

    section("Agent decisions")
    if act is None or act.empty:
        st.info("No agent activity yet.")
    else:
        pick = st.selectbox("Agent", ["All agents"] + sorted(act["agent"].unique()), label_visibility="collapsed", key="log_agent")
        d = act.sort_values("time", ascending=False)
        if pick != "All agents":
            d = d[d["agent"] == pick]
        rows = []
        for _, r in d.head(150).iterrows():
            k = _kind(r["decision"])
            rows.append([(f'<span class="dot {k}"></span>{to_local(r["time"], "%d %b, %H:%M")}', "t"),
                         (f'<b>{html.escape(_pretty(r["agent"]))}</b>', ""),
                         (f'{html.escape(_pretty(r["decision"]))}<br><span class="dim">{_short(r["detail"])}</span>', ""),
                         (f'<span class="bd {k}">{STATUS_TEXT[k]}</span>', "")])
        _table(["Time", "Agent", "Action", "Status"], rows, "No entries for this agent.")

    section("Alert notifications")
    if alerts is None or alerts.empty:
        st.info("No alerts yet.")
    else:
        aud = st.selectbox("Audience", ["All audiences", "public", "sensitive_groups", "outdoor_workers", "team"],
                           label_visibility="collapsed", key="log_audience")
        a = alerts.sort_values("time", ascending=False)
        if aud != "All audiences":
            a = a[a["audience"] == aud]
        lvl = {"watch": "info", "warning": "warn", "danger": "bad", "emergency": "bad"}
        rows = [[(to_local(r["time"], "%d %b, %H:%M"), "t"), (_pretty(r["event"]), ""),
                 (f'<span class="bd {lvl.get(str(r["level"]), "info")}">{html.escape(str(r["level"]))}</span>', ""),
                 (html.escape(str(r["label"])), ""), (html.escape(_pretty(r["audience"])), ""),
                 (f'<span class="dim">{_short(r["text"], 110)}</span>', "")] for _, r in a.head(150).iterrows()]
        _table(["Time", "Event", "Level", "Alert", "Audience", "Message"], rows, "No alerts for this audience.")

    section("LLM calls")
    if calls is None or calls.empty:
        st.info("No LLM calls logged yet.")
    else:
        d = calls.sort_values("time", ascending=False)
        rows = [[(to_local(r["time"], "%d %b, %H:%M"), "t"), (f'<b>{html.escape(_pretty(r["agent"]))}</b>', ""),
                 (html.escape(str(r["model"])), "dim"),
                 (f'<span class="bd {_kind(r["status"])}">{html.escape(_pretty(r["status"]))}</span>', ""),
                 (f'{float(r["latency_ms"] or 0):.0f} ms', "t"), (str(r["attempt"]), "t")] for _, r in d.head(150).iterrows()]
        _table(["When", "Agent", "Model", "Status", "Latency", "Attempt"], rows, "")
        with st.expander("Show prompt and response of the latest calls"):
            for _, r in d.head(5).iterrows():
                st.markdown(f"**{to_local(r['time'], '%d %b, %H:%M')} · {r['agent']} · {r['status']} · {float(r['latency_ms'] or 0):.0f} ms**")
                st.code(str(r["prompt"])[:1500], language=None)
                st.code(str(r["response"])[:1500] or "(no response)", language=None)


def home(fc, feats, state, rows):
    if fc is None or fc.empty:
        st.info("No forecast yet. It appears after the first hourly run of the agents.")
        return
    fc = _clean(fc).tail(24)
    now = fc.iloc[0]
    if feats is not None and not feats.empty:
        now = _clean(feats).iloc[-1]
    icon, sky = _sky(pd.Timestamp.now("UTC").tz_localize(None), now["precipitation"])
    back = "linear-gradient(120deg,#16244a,#3b3f7a 60%,#6b4f80)"
    photo = Path(__file__).parent / "assets" / "hero.jpg"
    if photo.exists():  # the photo covers the whole card; a dark fade on the left keeps the text readable
        data = base64.b64encode(photo.read_bytes()).decode()
        back = (f"linear-gradient(90deg,rgba(8,14,38,.82),rgba(8,14,38,.45) 30%,rgba(8,14,38,0) 52%),"
                f"url(data:image/jpeg;base64,{data}) right center/cover no-repeat,#14213f")
    cloud = _cloud_cover()
    if sky != "Rain" and cloud is not None:
        day = sky == "Dry day"
        icon, sky = (("☀️" if day else "🌙", "Clear") if cloud < 25 else
                     ("⛅" if day else "☁️", "Partly cloudy") if cloud < 70 else ("☁️", "Cloudy"))
    _hero_card(back, icon, sky, now["temperature"])

    metric_cards(fc, now if feats is not None and not feats.empty else None,
                 _clean(feats).tail(24) if feats is not None and not feats.empty else None)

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
        st.plotly_chart(ui.style_chart(fig), width="stretch")
    with st.container():
        head, more = st.columns([5, 1])
        head.markdown("#### Alerts")
        more.button("View All →", type="tertiary", on_click=st.session_state.__setitem__, args=("view", "🔔 Alerts"))
        _alert_cards(state)
        if rows is not None and not rows.empty:
            r = rows.iloc[-1]
            st.markdown(f'<div class="card"><small>Latest weather report</small><br><b>{html.escape(str(r["headline"]))}</b>'
                        f'<br><small>{html.escape(str(r["body"])[:160])}…</small></div>', unsafe_allow_html=True)