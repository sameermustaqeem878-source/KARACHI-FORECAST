"""Karachi 24-hour weather and air-quality forecast dashboard.

Run locally:   streamlit run app/streamlit_app.py
Deployed on:   Streamlit Community Cloud (secrets HOPSWORKS_API_KEY / HOPSWORKS_PROJECT)
Data comes from the Hopsworks Feature Store (or local CSVs when STORE_BACKEND=local).
"""
import datetime
import html
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import streamlit as st

# Streamlit secrets -> environment, before the project modules read it
try:
    for _k in ("HOPSWORKS_API_KEY", "HOPSWORKS_PROJECT"):
        if _k in st.secrets:
            os.environ.setdefault(_k, str(st.secrets[_k]))
    if "HOPSWORKS_API_KEY" in st.secrets:
        os.environ.setdefault("STORE_BACKEND", "hopsworks")
except Exception:
    pass

# Local runs: read keys from .env and use Hopsworks automatically when a key is there
# (otherwise the dashboard reads the old local CSV copy in data_store/). STORE_BACKEND=local still forces local.
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except Exception:
    pass
if os.getenv("HOPSWORKS_API_KEY"):
    os.environ.setdefault("STORE_BACKEND", "hopsworks")

import plotly.express as px
import plotly.graph_objects as go

import dashboard
import ui
from src import registry, run_hourly, store
from src.agents import drift as drift_cfg
from src.agents.common import compass, load_state, to_local

PKT = "Asia/Karachi"
TTL = 600
AUTO_REFRESH_STALE_HOURS = 1.0
GAP_HOURS = 6  # holes up to this many hours are joined by a line; longer holes stay visible as breaks
LEVEL_RANK = {"watch": 1, "warning": 2, "danger": 3, "emergency": 4}
COLORS = {
    "aqi": "#b4442c",
    "temperature": "#d9822b",
    "precipitation": "#3b78b5",
    "humidity": "#2a9d8f",
    "uv_index": "#8e5ea2",
    "wind_speed": "#4f6d7a",
    "wind_direction": "#4f6d7a",
}
EDA_COLS = ["aqi", "temperature", "precipitation", "humidity", "uv_index", "wind_speed", "pressure", "pm2_5"]
LABELS = {
    "aqi": "Air quality (AQI)",
    "temperature": "Temperature (°C)",
    "precipitation": "Precipitation (mm/h)",
    "humidity": "Humidity (%)",
    "uv_index": "UV index",
    "wind_speed": "Wind speed (km/h)",
    "pressure": "Pressure (hPa)",
    "pm2_5": "PM2.5 (µg/m³)",
}

st.set_page_config(page_title="Karachi forecast", page_icon="🌤️", layout="wide")


# ------------------------------------------------------------------ data access (cached)
@st.cache_data(ttl=TTL, show_spinner="Loading data from Hopsworks...")
def _load_table(name):
    df = store.read_table(name)
    if df is None:
        raise LookupError(name)
    df = df[df.index.notna()]      # a row without a time cannot be placed on any chart
    if df.empty:
        raise LookupError(name)
    return df


@st.cache_data(ttl=TTL, show_spinner="Loading data from Hopsworks...")
def _load_rows(name):
    df = store.read_rows(name)
    if df is None:
        raise LookupError(name)
    return df


@st.cache_data(ttl=TTL, show_spinner="Loading data from Hopsworks...")
def _load_state():
    s = load_state()
    if not s:
        raise LookupError("state")
    return s


@st.cache_data(ttl=TTL, show_spinner="Loading data from Hopsworks...")
def _load_champions():
    c = registry.load_champions()
    if not c:
        raise LookupError("champions")
    return c


def get_table(name):
    try:
        return _load_table(name)
    except LookupError:
        return None


def get_rows(name):
    try:
        return _load_rows(name)
    except LookupError:
        return None


def get_state():
    try:
        return _load_state()
    except LookupError:
        return {}


def get_champions():
    try:
        return _load_champions()
    except LookupError:
        return {}


def _is_data_stale(max_age_hours=AUTO_REFRESH_STALE_HOURS):
    fc = get_table("forecasts")
    if fc is None or fc.empty:
        return True
    if "data_until" not in fc.columns:
        return True
    try:
        data_until = pd.Timestamp(fc.sort_index()["data_until"].iloc[-1])
        if data_until.tzinfo is not None:
            data_until = data_until.tz_convert("UTC").tz_localize(None)
        now_utc = pd.Timestamp.now("UTC").tz_localize(None)
        age_hours = (now_utc - data_until) / pd.Timedelta(hours=1)
        return age_hours >= max_age_hours
    except Exception:
        return True


def sync_on_reload(force=False):
    already_checked = st.session_state.get("auto_synced_on_load", False)
    if not force and already_checked:      # only once per visit: moving between pages must not start it again
        return
    st.session_state["auto_synced_on_load"] = True
    if not force and not _is_data_stale():
        return
    try:
        if force:   # the Refresh button keeps the small spinner
            with st.spinner("Fetching latest weather, AQI, and forecast data..."):
                run_hourly.main()
        else:       # first load: the start-up screen covers the fetch, and stays at least 2.5 s
            splash, started = st.empty(), time.time()
            splash.markdown(ui.splash_html(animate=False), unsafe_allow_html=True)
            try:
                run_hourly.main()
            finally:
                time.sleep(max(0.0, 2.5 - (time.time() - started)))
                splash.empty()
        st.cache_data.clear()
        st.session_state["last_sync_status"] = "Updated with latest pipeline run"
    except Exception as e:
        st.cache_data.clear()
        st.session_state["last_sync_status"] = f"Auto-refresh skipped: {type(e).__name__}: {e}"


# ------------------------------------------------------------------ helpers
def safe_int(val, default=0):
    if val is None:
        return default
    try:
        if pd.isna(val):
            return default
        fval = float(val)
        if not math.isfinite(fval):
            return default
        return int(round(fval))
    except (TypeError, ValueError):
        return default


def safe_float(val, default=0.0):
    if val is None:
        return default
    try:
        if pd.isna(val):
            return default
        fval = float(val)
        if not math.isfinite(fval):
            return default
        return fval
    except (TypeError, ValueError):
        return default


def hourly_series(s, max_gap=GAP_HOURS):
    """Series on a complete hourly grid. Holes of up to `max_gap` hours are filled by straight-line
    interpolation so the chart line stays connected; longer holes stay empty (a visible break)."""
    if s is None or s.empty:
        return pd.Series(dtype="float64")
    clean = pd.to_numeric(s, errors="coerce")
    clean = clean[~clean.index.duplicated(keep="last")].sort_index()
    if clean.empty:
        return clean
    grid = pd.date_range(clean.index.min().floor("h"), clean.index.max().floor("h"), freq="1h")
    aligned = clean.reindex(clean.index.floor("h"))
    aligned = aligned[~aligned.index.duplicated(keep="last")]
    out = aligned.reindex(grid)
    if max_gap:
        na = out.isna()
        hole_len = na.groupby((~na).cumsum()).transform("sum")
        out = out.mask(na & (hole_len <= max_gap), out.interpolate(limit_area="inside"))
    return out


def show_fig(fig):
    ui.style_chart(fig)
    try:
        st.plotly_chart(fig, width="stretch")
    except Exception:
        st.plotly_chart(fig, use_container_width=True)


def show_df(df, **kw):
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kw)
    except Exception:
        st.dataframe(df, use_container_width=True, hide_index=True, **kw)


def local_index(idx):
    return pd.DatetimeIndex(idx).tz_localize("UTC").tz_convert(PKT)


def local_col(s):
    return pd.to_datetime(s).dt.tz_localize("UTC").dt.tz_convert(PKT).dt.strftime("%d %b %H:%M")


def _is_time_chart(fig):
    """True when x is real time covering at most 5 days (forecast cards); long histories keep their own date labels."""
    for trace in fig.data:
        x = getattr(trace, "x", None)
        if x is not None and len(x):
            if not isinstance(x[0], (pd.Timestamp, np.datetime64, datetime.datetime)):
                return False
            xs = pd.to_datetime(pd.Series(list(x)))
            return (xs.max() - xs.min()) <= pd.Timedelta(days=5)
    return False


def _rgba(hex_colour, alpha):
    h = hex_colour.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


def layout(fig, title, unit="", height=330, sub=""):
    """Common look for every chart: left-aligned title with a small summary, calm grid, 12-hourly time labels."""
    text = f"<b>{title}</b>" + (f"  <span style='font-size:12px;color:#9fb0d6'>{sub}</span>" if sub else "")
    fig.update_layout(
        title=dict(text=text, x=0.02, xanchor="left", y=0.95, font=dict(size=17)),
        yaxis_title=None, height=height,
        margin=dict(l=12, r=12, t=66, b=14),
        legend=dict(orientation="h", x=1, xanchor="right", y=1.13, font=dict(size=12), bgcolor="rgba(0,0,0,0)"),
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#0b1328", bordercolor="#31508f", font=dict(color="#e8eefc", size=13)),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, ticks="outside", tickcolor="#31508f", linecolor="#26355c")
    if _is_time_chart(fig):   # clock labels only where x really is time; names and months keep their own labels
        fig.update_xaxes(tickformat="%a %-I %p", dtick=12 * 3600 * 1000)
    fig.update_yaxes(gridcolor="rgba(143,162,255,.12)", zeroline=False)
    fig.update_layout(yaxis_title=dict(text=unit or None, font=dict(size=12, color="#9fb0d6")))
    return fig


def _now_marker(fig, x):
    fig.add_shape(type="line", x0=x, x1=x, yref="paper", y0=0, y1=1, line=dict(color="#5a6a99", width=1, dash="dot"))
    fig.add_annotation(x=x, yref="paper", y=1, text="Now", showarrow=False, yshift=-2, xanchor="left", xshift=4,
                       font=dict(size=11, color="#9fb0d6"))


def safe(fn):
    try:
        fn()
    except Exception as e:  # one broken tab must not take the whole dashboard down
        st.error(f"This tab failed: {type(e).__name__}: {e}")
        import traceback
        tb = traceback.format_exc()
        print(tb)
        with st.expander("Technical details"):
            st.code(tb)


def empty(msg):
    st.info(msg)


# ------------------------------------------------------------------ tab: forecast
def fig_metric(fc, obs, col, color):
    f = go.Figure()
    unit = LABELS[col].split("(")[1].rstrip(")") if "(" in LABELS[col] else ""
    name = LABELS[col].split(" (")[0]
    s_obs = hourly_series(obs[col]) if obs is not None and col in obs.columns else pd.Series(dtype=float)
    s_fc = hourly_series(fc[col])
    if not s_obs.empty:
        f.add_trace(go.Scatter(x=local_index(s_obs.index), y=s_obs, name="Observed", mode="lines", connectgaps=False,
                               line=dict(color="#7e8db5", width=1.8, dash="dot"),
                               hovertemplate="%{y:.1f} " + unit + "<extra>Observed</extra>"))
    sub = ""
    if not s_fc.empty:
        x_fc = local_index(s_fc.index)
        f.add_trace(go.Scatter(
            x=x_fc, y=s_fc, name="Forecast", mode="lines", connectgaps=False,
            line=dict(color=color, width=3.2, shape="spline", smoothing=0.7),
            fill="tozeroy", fillgradient=dict(type="vertical", colorscale=[[0, _rgba(color, 0)], [1, _rgba(color, .38)]]),
            hovertemplate="%{y:.1f} " + unit + "<extra>Forecast</extra>"))
        top = s_fc.idxmax()
        peak = float(s_fc.max())
        f.add_trace(go.Scatter(x=[local_index(pd.DatetimeIndex([top]))[0]], y=[peak], mode="markers+text", showlegend=False,
                               text=[f"{peak:.0f}"], textposition="top center", textfont=dict(color="#fff", size=13),
                               marker=dict(size=11, color=color, line=dict(color="#fff", width=2)), hoverinfo="skip"))
        when_peak = local_index(pd.DatetimeIndex([top]))[0].strftime("%I %p").lstrip("0")
        sub = f"peak {peak:.0f}{(' ' + unit) if unit and unit != '%' else unit} at {when_peak}"
        _now_marker(f, x_fc[0])
        lo = float(min(s_fc.min(), s_obs.min() if not s_obs.empty else s_fc.min()))
        hi = float(max(s_fc.max(), s_obs.max() if not s_obs.empty else s_fc.max()))
        pad = max((hi - lo) * 0.18, 1.0)
        f.update_yaxes(range=[max(0, lo - pad) if lo >= 0 else lo - pad, hi + pad * 1.4])
    return layout(f, name, unit if unit not in ("%",) else "%", sub=sub)


def fig_rain(fc):
    s_prec = hourly_series(fc["precipitation"], max_gap=0)
    s_prob = hourly_series(fc["rain_probability"])
    f = go.Figure()
    if not s_prec.empty:
        f.add_trace(
            go.Bar(
                x=local_index(s_prec.index),
                y=s_prec,
                name="precipitation (mm/h)",
                marker=dict(color=_rgba(COLORS["precipitation"], .9), line=dict(width=0)),
                hovertemplate="%{y:.2f} mm/h<extra>Rain</extra>",
            )
        )
    if not s_prob.empty:
        f.add_trace(
            go.Scatter(
                x=local_index(s_prob.index),
                y=s_prob,
                name="rain probability (%)",
                yaxis="y2",
                mode="lines",
                connectgaps=False,
                line=dict(color="#a78bfa", width=2.6, shape="spline", smoothing=0.7),
                marker=dict(size=0),
                hovertemplate="%{y:.0f}%<extra>Chance</extra>",
            )
        )
    f.update_layout(yaxis2=dict(overlaying="y", side="right", range=[0, 100], tickvals=[0, 25, 50, 75, 100], ticksuffix="%", showgrid=False, zeroline=False))
    top = max(1.0, safe_float(fc["precipitation"].max()) * 1.2)  # trace rain stays visibly small
    f.update_layout(yaxis_range=[0, top])
    return layout(f, "Rain: amount and probability", "mm/h")


def fig_wind_dir(fc):
    # no interpolation here: averaging 350° and 10° would draw a line through 180°
    s_wd = hourly_series(fc["wind_direction"], max_gap=0)
    dirs = [safe_float(d, np.nan) for d in s_wd]
    f = go.Figure(
        go.Scatter(
            x=local_index(s_wd.index),
            y=dirs,
            mode="markers",
            text=[compass(safe_int(d, 0)) if pd.notna(d) else "" for d in dirs],
            name="Direction",
            hovertemplate="%{text} (%{y:.0f}°)<extra></extra>",
            marker=dict(size=9, color="#8fa2ff", line=dict(color="#e8eefc", width=1)),
        )
    )
    f.update_yaxes(tickvals=[0, 90, 180, 270, 360], ticktext=["N", "E", "S", "W", "N"], range=[-20, 380])
    return layout(f, "Wind direction", "")


def forecast_charts(fc, obs):
    # charts
    left, right = st.columns(2)
    with left:
        show_fig(fig_metric(fc, obs, "aqi", COLORS["aqi"]))
        show_fig(fig_rain(fc))
        show_fig(fig_metric(fc, obs, "uv_index", COLORS["uv_index"]))
        show_fig(fig_wind_dir(fc))
    with right:
        show_fig(fig_metric(fc, obs, "temperature", COLORS["temperature"]))
        show_fig(fig_metric(fc, obs, "humidity", COLORS["humidity"]))
        show_fig(fig_metric(fc, obs, "wind_speed", COLORS["wind_speed"]))


# ---- chart cards for the Forecast details page: icon and title, big current value on the left, graph on the right
CARD_CSS = """<style>
[class*="st-key-mc-"]{border:1px solid rgba(110,160,255,.38);border-radius:18px;padding:14px 18px 6px;margin-bottom:14px;
 background:linear-gradient(135deg,rgba(70,120,255,.16),rgba(255,255,255,.015) 60%),rgba(9,18,42,.62);
 box-shadow:0 0 0 1px rgba(77,159,255,.10),0 0 26px rgba(77,159,255,.14)}
.mc-head{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:6px}
.mc-title{display:flex;align-items:center;gap:12px;font-size:19px;font-weight:700;white-space:nowrap}
.mc-ico{width:40px;height:40px;display:flex;align-items:center;justify-content:center;filter:drop-shadow(0 0 7px currentColor)}
.mc-key{display:flex;gap:16px;font-size:12.5px;color:#cfd8f3;align-items:center}
.mc-key i{display:inline-block;vertical-align:middle;margin-right:6px}
.mc-left{display:flex;flex-direction:column;justify-content:center;height:215px;gap:6px;border-right:1px solid rgba(160,190,255,.28);padding-right:12px}
.mc-big{font-size:40px;font-weight:700;line-height:1;white-space:nowrap}
.mc-big small{font-size:20px;font-weight:400;opacity:.85;margin-left:2px}
.mc-sub{color:#b6c2e0;font-size:13.5px;line-height:1.5}
.mc-bar{height:12px;border-radius:7px;background:rgba(255,255,255,.12);overflow:hidden;margin-top:6px;max-width:150px}
.mc-bar span{display:block;height:100%;border-radius:7px}
[class*="st-key-mc-"] [data-testid="stPlotlyChart"]{background:transparent !important;border:none !important;padding:0 !important}
.mc-badge{display:inline-block;border-radius:14px;padding:4px 14px;font-size:13px;font-weight:600;width:fit-content}
</style>"""


def _level(col, v):
    """(label, colour) describing a value in words."""
    if col == "humidity":
        return ("Dry", "#f59a3d") if v < 30 else ("Comfortable", "#43e0a0") if v < 60 else ("Humid", "#ffd34d") if v < 75 else ("Very humid", "#ef5b5b")
    if col == "uv_index":
        return ("Low", "#43e0a0") if v < 3 else ("Moderate", "#ffd34d") if v < 6 else ("High", "#f59a3d") if v < 8 else ("Very high", "#ef5b5b")
    return "", "#4d9fff"


def _card_left(col, fc, accent):
    first = fc[col].iloc[0]
    f = fc[col]
    if col == "aqi":
        _, name, bg, _, _ = ui.band(float(first))
        return (f'<div class="mc-big">{first:.0f}<small> AQI</small></div><div class="mc-bar"><span style="width:{min(first / 300, 1) * 100:.0f}%;'
                f'background:{bg}"></span></div>'), name, bg
    if col == "temperature":
        night = not 6 <= int(to_local(pd.Timestamp.now("UTC").tz_localize(None), "%H")) < 18
        return (f'<div class="mc-big">{first:.0f}<small>°C</small></div><div class="mc-sub">Low {f.min():.0f}° &nbsp;·&nbsp; High {f.max():.0f}°</div>'
                f'{dashboard._svg("moon" if night else "sun", "#cfd8ff" if night else "#ffb12e", 34)}'), "", accent
    if col == "precipitation":
        chance = fc["rain_probability"].max() if "rain_probability" in fc.columns else float("nan")
        return (f'{dashboard._svg("drop", "#3db8f5", 30)}<div class="mc-big">{f.sum():.1f}<small> mm</small></div><div class="mc-sub">Total rain</div>'
                f'{dashboard._svg("cloud", "#9cc4ff", 28)}<div class="mc-big" style="font-size:28px">{chance:.0f}<small>%</small></div>'
                f'<div class="mc-sub">Chance</div>'), "", accent
    if col in ("humidity", "uv_index"):
        label, colour = _level(col, float(first))
        unit = "%" if col == "humidity" else ""
        return (f'<div class="mc-big">{first:.0f}{("<small>" + unit + "</small>") if unit else ""}</div>'
                f'<span class="mc-badge" style="background:{colour}33;color:{colour}">{label}</span>'), "", accent
    if col == "wind_speed":
        wd = fc["wind_direction"].iloc[0]
        return (f'<div class="mc-big">{first:.0f}<small> km/h</small></div>'
                f'<div class="mc-sub">{"From " + compass(int(wd)) if pd.notna(wd) else ""}</div>'), "", accent
    wd = fc["wind_direction"].iloc[0]
    return (f'<div class="mc-big">{compass(int(wd)) if pd.notna(wd) else "-"}</div>'
            f'<div class="mc-sub">{wd:.0f}° (where the wind comes from)</div>'), "", accent


def _card_fig(fc, obs, col, accent):
    """The graph part of a card: smooth filled forecast line, dotted observed line, one highlighted peak with a tooltip."""
    f = go.Figure()
    unit = LABELS[col].split("(")[1].rstrip(")") if "(" in LABELS[col] else ""
    s_obs = hourly_series(obs[col]) if obs is not None and col in obs.columns else pd.Series(dtype=float)
    s_fc = hourly_series(fc[col])
    if not s_obs.empty:      # 24 h measured + 24 h forecast = 48 h, so five time labels fit like in the design
        s_obs = s_obs[s_obs.index >= s_obs.index.max() - pd.Timedelta(hours=24)]

    def _dots(n):
        return [6 if i % 6 == 0 else 0 for i in range(n)]

    def _fill(alpha):
        return dict(type="vertical", colorscale=[[0, _rgba(accent, 0)], [1, _rgba(accent, alpha)]])

    # measured hours: solid line and fill; forecast hours: the same colour, dashed, continuing from the last measured point
    if not s_obs.empty:
        f.add_trace(go.Scatter(x=local_index(s_obs.index), y=s_obs, mode="lines+markers", connectgaps=False, showlegend=False,
                               line=dict(color=accent, width=3, shape="spline", smoothing=0.7),
                               marker=dict(size=_dots(len(s_obs)), color=accent, line=dict(color="#fff", width=1.5)),
                               fill="tozeroy", fillgradient=_fill(.34), hovertemplate="%{y:.1f} " + unit + "<extra>Observed</extra>"))
    s_line = pd.concat([s_obs.dropna().tail(1), s_fc]) if not s_obs.empty and not s_obs.dropna().empty else s_fc
    x_fc = local_index(s_line.index)
    f.add_trace(go.Scatter(x=x_fc, y=s_line, mode="lines+markers", connectgaps=False, showlegend=False,
                           line=dict(color=accent, width=3, shape="spline", smoothing=0.7, dash="dash"),
                           marker=dict(size=_dots(len(s_line)), color=accent, line=dict(color="#fff", width=1.5)),
                           fill="tozeroy", fillgradient=_fill(.18), hovertemplate="%{y:.1f} " + unit + "<extra>Forecast</extra>"))
    lo = float(min(s_fc.min(), s_obs.min() if not s_obs.empty else s_fc.min()))
    hi = float(max(s_fc.max(), s_obs.max() if not s_obs.empty else s_fc.max()))
    pad = max((hi - lo) * 0.2, 1.0)
    lo_axis = max(0, lo - pad) if lo >= 0 else lo - pad
    f.update_yaxes(range=[lo_axis, hi + pad * 1.9])
    top = s_fc.idxmax()
    tx = local_index(pd.DatetimeIndex([top]))[0]
    f.add_shape(type="line", x0=tx, x1=tx, y0=lo_axis, y1=float(s_fc.max()), line=dict(color="#e8eefc", width=1.2, dash="dash"))
    f.add_trace(go.Scatter(x=[tx], y=[float(s_fc.max())], mode="markers", showlegend=False, hoverinfo="skip",
                           marker=dict(size=13, color=accent, line=dict(color="#fff", width=2.5))))
    when = tx.strftime("%a, ") + tx.strftime("%I %p").lstrip("0")
    unit_txt = "" if unit in ("", "%") else f" {unit}"
    f.add_annotation(x=tx, y=float(s_fc.max()), text=f"<b>{s_fc.max():.0f}{'%' if unit == '%' else ''}{unit_txt}</b><br>{when}", showarrow=True,
                     arrowhead=0, arrowcolor="rgba(0,0,0,0)", ay=-40, ax=0, bgcolor="rgba(8,16,38,.95)", bordercolor=accent,
                     borderwidth=1.2, borderpad=6, font=dict(color="#fff", size=12))
    layout(f, "", unit="", height=215)
    f.update_layout(title=None, margin=dict(l=8, r=8, t=52, b=10), showlegend=False)
    f.update_xaxes(dtick=12 * 3600 * 1000, tickangle=0)
    return f


def _compact(fig):
    fig.update_layout(title=None, legend=dict(visible=False), height=215, margin=dict(l=8, r=8, t=52, b=10))
    fig.update_xaxes(dtick=6 * 3600 * 1000, tickformat="%-I %p", tickangle=0)   # these two show only the next 24 h
    return fig


def forecast_cards(fc, obs):
    st.markdown(CARD_CSS, unsafe_allow_html=True)
    cards = [("aqi", "Air Quality (AQI)", "leaf"), ("temperature", "Temperature", "therm"), ("precipitation", "Rain: Amount and Probability", "umb"),
             ("humidity", "Humidity", "drop"), ("uv_index", "UV Index", "sun"), ("wind_speed", "Wind Speed", "wind"),
             ("wind_direction", "Wind Direction", "compass")]
    for i in range(0, len(cards), 2):
        for slot, (col, title, icon) in zip(st.columns(2), cards[i:i + 2]):
            with slot, st.container(key=f"mc-{col}"):
                try:
                    accent = ui.band(float(fc["aqi"].max()))[2] if col == "aqi" else COLORS.get(col, "#4d9fff")
                    if col in ("wind_speed", "wind_direction", "uv_index", "precipitation"):
                        accent = {"wind_speed": "#6fb4ff", "wind_direction": "#8fa2ff", "uv_index": "#b57bff", "precipitation": "#4da3ff"}[col]
                    if col == "humidity":
                        accent = "#2fa8ff"
                    if col == "temperature":
                        accent = "#ff9a3d"
                    left_html, status, colour = _card_left(col, fc, accent)
                    rain_key = (f'<span><i style="width:10px;height:10px;border-radius:2px;background:#4da3ff"></i>Precipitation</span>'
                                f'<span><i style="width:18px;border-top:3px solid #a78bfa"></i>Probability</span>')
                    key = (f'<span style="display:flex;align-items:center;gap:8px"><i style="width:10px;height:10px;border-radius:50%;'
                           f'background:{colour};display:inline-block"></i>{status}</span>' if status else
                           f'<span><i style="width:9px;height:9px;border-radius:50%;background:{_rgba(accent, .7)}"></i>Observed</span>'
                           f'<span><i style="width:18px;border-top:2px dashed {accent}"></i>Forecast</span>')
                    if col == "precipitation":
                        key = rain_key
                    st.markdown(f'<div class="mc-head"><div class="mc-title"><span class="mc-ico" style="'
                                f'color:{accent}">{dashboard._svg(icon, accent, 22)}</span>{title}</div><div class="mc-key">{key}</div></div>',
                                unsafe_allow_html=True)
                    a, b = st.columns([1, 3], vertical_alignment="center")
                    a.markdown(f'<div class="mc-left">{left_html}</div>', unsafe_allow_html=True)
                    if col == "precipitation":
                        fig = _compact(fig_rain(fc))
                    elif col == "wind_direction":
                        fig = _compact(fig_wind_dir(fc))
                    else:
                        fig = _card_fig(fc, obs, col, accent)
                    with b:
                        show_fig(fig)
                except Exception as e:      # one broken card must not hide the others
                    st.caption(f"{title}: could not be drawn ({e})")


def tab_forecast():
    fc = get_table("forecasts")
    if fc is None or fc.empty:
        return empty("No forecast yet. It appears after the first hourly run of the agents.")
    fc = fc.sort_index()
    fc = fc[~fc.index.duplicated(keep="last")].tail(24)

    state = get_state()
    feats = get_table("weather_features")
    if feats is not None and not feats.empty:
        obs = feats.sort_index()
        obs = obs[~obs.index.duplicated(keep="last")].tail(48)
    else:
        obs = None

    issued, data_until = fc["issued_at"].iloc[-1], pd.Timestamp(fc["data_until"].iloc[-1])
    age_h = (pd.Timestamp.now("UTC").tz_localize(None) - data_until) / pd.Timedelta(hours=1)
    dashboard.page_head("Forecast details", f"Next 24 hours · issued {to_local(issued, '%a %d %b, %H:%M')} · "
                        f"based on data up to {to_local(data_until, '%H:%M')} (Karachi time)")
    if age_h > 3:
        st.warning(
            f"The newest data is {age_h:.0f} hours old, so the forecast may be out of date "
            f"(the hourly job may have failed - see the Failures tab)."
        )

    # hours missing inside the saved data (e.g. failed hourly runs) show up as gaps in the charts
    span_h = (fc.index.max() - fc.index.min()) / pd.Timedelta(hours=1) + 1
    missing_fc = int(span_h - len(fc))
    missing_obs = 0
    if obs is not None and len(obs) > 1:
        missing_obs = int((obs.index.max() - obs.index.min()) / pd.Timedelta(hours=1) + 1 - len(obs))
    if missing_fc > 0 or missing_obs > 0:
        st.warning(
            f"Some hours are missing in the saved data ({missing_obs} observed, {missing_fc} forecast). "
            f"Short holes (up to {GAP_HOURS} h) are joined by a line; longer ones show as breaks. "
            f"This usually means hourly runs failed - see the Failures tab."
        )

    # news-style report
    reports = get_rows("weather_reports")
    if reports is not None and not reports.empty:
        dashboard.report_card(reports.iloc[-1])
    else:
        empty("No weather report yet.")

    # active alerts
    dashboard.section("Active alerts")
    dashboard._alert_cards(state)
    st.caption("Full advice for each alert is on the Alerts page.")

    # summary numbers
    dashboard.section("Next 24 hours at a glance")
    dashboard.metric_cards(fc)

    dashboard.section("Charts")
    forecast_cards(fc, obs)
    st.caption(
        "Grey = what was measured in the last 48 hours, colour = forecast. "
        "Models that do not beat the naive baseline (see Models tab) are replaced by the naive forecast."
    )

    used = fc["models"].iloc[-1] if "models" in fc.columns else None
    if used:
        with st.expander("Which model produced each forecast"):
            show_df(pd.DataFrame(json.loads(used).items(), columns=["metric", "model"]))


# ------------------------------------------------------------------ tab: agent activity
def tab_agents():
    dashboard.agent_logs(get_state(), get_rows("alerts"), get_rows("agent_activity"), get_rows("agent_call_log"))


# ------------------------------------------------------------------ tab: drift
def _drift_bars(names, values, limit, title, unit):
    bad = [safe_float(v, 0.0) > limit for v in values]
    f = go.Figure(go.Bar(x=names, y=values, marker=dict(color=["#ef5b5b" if b else "#4d9fff" for b in bad], cornerradius=6),
                         hovertemplate="%{x}: %{y:.3f}<extra></extra>"))
    f.add_hline(y=limit, line_dash="dash", line_color="#ffd34d", line_width=1.5,
                annotation_text=f"threshold {limit:g}", annotation_font=dict(color="#ffd34d", size=12), annotation_position="top left")
    f.update_layout(showlegend=False)
    f.update_yaxes(range=[0, max(max((safe_float(v, 0.0) for v in values), default=0), limit) * 1.25])
    return layout(f, title, unit), sum(bad)


def _drift_table(df, limit, first_col):
    rows = []
    for _, r in df.iterrows():
        v = safe_float(r.iloc[1], 0.0)
        bad = v > limit
        rows.append([(f"<b>{html.escape(str(r[first_col]))}</b>", ""), (f"{v:.3f}", "t"),
                     (f'<span class="bd {"bad" if bad else "ok"}">{"Drift" if bad else "Stable"}</span>', "")])
    dashboard._table([first_col.capitalize(), "Score", "Status"], rows, "")


def tab_drift():
    dashboard.page_head("Drift", "Are the data or the models changing over time?")
    st.markdown(dashboard.LOG_CSS, unsafe_allow_html=True)
    dm = get_state().get("drift_metrics")
    if not dm:
        empty("The Drift Agent has not run yet.")
    else:
        d = pd.DataFrame(dm["data"]).T.rename_axis("feature").reset_index()
        n_data = int((d["psi"].map(lambda v: safe_float(v, 0.0)) > drift_cfg.PSI_THRESHOLD).sum())
        m = pd.DataFrame(dm["model"]).T.rename_axis("metric").reset_index() if dm["model"] else None
        n_model = int((m["ratio"].map(lambda v: safe_float(v, 0.0)) > drift_cfg.MODEL_MAE_RATIO).sum()) if m is not None else 0
        st.caption(f"Last check: {to_local(dm['checked_at'], '%a %d %b, %H:%M')} (Karachi time)")
        cards = [("Data drift", "Detected" if dm["data_drift"] else "None", "#ef5b5b" if dm["data_drift"] else "#43e0a0",
                  f"{n_data} of {len(d)} features above the limit (alarm at {drift_cfg.MIN_FEATURES_DRIFTED})"),
                 ("Model drift", "Detected" if dm["model_drift"] else "None", "#ef5b5b" if dm["model_drift"] else "#43e0a0",
                  f"{n_model} of {len(m)} forecasts worse than usual" if m is not None else "not enough saved forecasts yet")]
        st.markdown('<div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(260px,1fr))">' + "".join(
            f'<div class="card" style="--c:{c}">{t}<b style="font-size:28px;color:{c}">{v}</b><small>{n}</small></div>'
            for t, v, c, n in cards) + "</div>", unsafe_allow_html=True)

        dashboard.section("Data drift")
        st.caption(f"Last {drift_cfg.LIVE_DAYS} days compared with the {drift_cfg.REF_DAYS} days before. PSI above "
                   f"{drift_cfg.PSI_THRESHOLD} means a feature looks different; data drift needs at least "
                   f"{drift_cfg.MIN_FEATURES_DRIFTED} such features.")
        fig, _ = _drift_bars(list(d["feature"]), list(d["psi"]), drift_cfg.PSI_THRESHOLD, "PSI per feature", "PSI")
        show_fig(fig)
        _drift_table(d[["feature", "psi"]], drift_cfg.PSI_THRESHOLD, "feature")

        dashboard.section("Model drift")
        if m is not None:
            st.caption(f"Recent forecast error divided by the error seen in validation. Above {drift_cfg.MODEL_MAE_RATIO} means the model got worse.")
            fig, _ = _drift_bars(list(m["metric"]), list(m["ratio"]), drift_cfg.MODEL_MAE_RATIO, "Recent MAE / validation MAE", "ratio")
            show_fig(fig)
            _drift_table(m[["metric", "ratio"]], drift_cfg.MODEL_MAE_RATIO, "metric")
        else:
            empty("Not enough saved forecasts with known outcomes yet (needs 24+ hours of history).")

    dashboard.section("Drift events")
    log = get_rows("drift_log")
    if log is None or log.empty:
        empty("No drift events logged yet.")
    else:
        rows = []
        for _, r in log.sort_values("time", ascending=False).head(200).iterrows():
            act = str(r["action"])
            k = dashboard._kind(act) if act.strip() else "skip"
            rows.append([(to_local(r["time"], "%d %b, %H:%M"), "t"), (html.escape(dashboard._pretty(r["metric"])), ""),
                         (html.escape(dashboard._pretty(r["drift_type"])), ""), (f'{safe_float(r["score"]):.3f}', "t"),
                         (f'{safe_float(r["threshold"]):.3f}', "t"), (f'<span class="bd {k}">{html.escape(dashboard._pretty(act))}</span>', "")])
        dashboard._table(["Time", "Metric", "Type", "Score", "Threshold", "Action"], rows, "")


# ------------------------------------------------------------------ tab: failures
def _num(v, digits=2, suffix=""):
    """Number for display; '-' when the value is missing."""
    try:
        if v is None or pd.isna(v):
            return "-"
        return f"{float(v):.{digits}f}{suffix}"
    except (TypeError, ValueError):
        return "-"


FAMILY_NAMES = {"lightgbm": "LightGBM", "lstm": "LSTM", "sarimax": "SARIMAX", "xgboost": "XGBoost", "naive": "Naive baseline",
                "random_forest": "Random forest", "ridge": "Ridge regression"}


def _bar_card(names, values, colours, title, unit, zero_line=False, integer=False):
    f = go.Figure(go.Bar(x=names, y=values, marker=dict(color=colours, cornerradius=6),
                         hovertemplate="%{x}: %{y:.2f}<extra></extra>"))
    f.update_layout(showlegend=False, bargap=0.55)
    if integer:
        f.update_yaxes(dtick=1, rangemode="tozero")
    if zero_line:
        f.add_hline(y=0, line_color="#9fb0d6", line_width=1)
    return layout(f, title, unit)


def _stat_cards(cards):
    st.markdown('<div class="grid" style="margin-top:14px">' + "".join(
        f'<div class="card" style="--c:{c}">{t}<b style="font-size:28px;color:{vc}">{v}</b><small>{n}</small></div>'
        for t, v, n, c, vc in cards) + "</div>", unsafe_allow_html=True)


def tab_failures():
    dashboard.page_head("Failures", "AI calls that went wrong, and why")
    st.markdown(dashboard.LOG_CSS, unsafe_allow_html=True)
    calls, fails = get_rows("agent_call_log"), get_rows("failure_log")
    n_fail = 0 if fails is None else len(fails)
    cards = []
    if calls is not None and not calls.empty:
        okc = calls[calls["status"] == "ok"]
        rate = 100 * len(okc) / len(calls)
        rate_col = "#43e0a0" if rate >= 95 else "#ffd34d" if rate >= 80 else "#ff6b78"
        cards += [("LLM calls", str(len(calls)), "all time", "#4d9fff", "#fff"),
                  ("Success rate", f"{rate:.0f}%", "calls that returned an answer", rate_col, rate_col),
                  ("Median latency", f"{safe_float(okc['latency_ms'].median()):.0f} ms" if len(okc) else "-", "typical answer time", "#8b7cf6", "#fff")]
    cards.append(("Failures logged", str(n_fail), "needs a look" if n_fail else "all clear",
                  "#ff6b78" if n_fail else "#43e0a0", "#ff8a94" if n_fail else "#43e0a0"))
    _stat_cards(cards)

    dashboard.section("Failed agent calls")
    if fails is None or fails.empty:
        st.markdown('<div class="card" style="--c:#43e0a0;border-left:4px solid #43e0a0;display:flex;gap:16px;align-items:center">'
                    '<span style="font-size:30px;color:#43e0a0">✓</span><div><b style="font-size:18px">No failures logged</b><br>'
                    '<small>Every AI call so far returned an answer.</small></div></div>', unsafe_allow_html=True)
        return
    d = fails.sort_values("time", ascending=False)
    by = d.groupby("agent").size().rename("failures").reset_index()
    show_fig(_bar_card(list(by["agent"]), list(by["failures"]), ["#ef5b5b"] * len(by), "Failures per agent", "failures", integer=True))
    rows = [[(to_local(r["time"], "%d %b, %H:%M"), "t"), (f'<b>{html.escape(dashboard._pretty(r["agent"]))}</b>', ""),
             (html.escape(str(r["model"])), "dim"),
             (f'<span class="bd bad">Failed</span><br><span class="dim">{dashboard._short(r["error"], 150)}</span>', ""),
             (f'{safe_float(r["latency_ms"]):.0f} ms', "t")] for _, r in d.head(300).iterrows()]
    dashboard._table(["Time", "Agent", "Model", "Error", "Latency"], rows, "")


# ------------------------------------------------------------------ tab: models
def tab_models():
    dashboard.page_head("Models", "The best model for each forecast, and how it compares with a simple guess")
    st.markdown(dashboard.LOG_CSS, unsafe_allow_html=True)
    ch = get_champions()
    if not ch:
        return empty("No trained models yet.")
    items = []
    for k, v in ch.items():
        items.append(dict(metric=k, family=v.get("family"), rmse=v.get("rmse"), mae=v.get("mae"), r2=v.get("r2"),
                          naive=v.get("naive_rmse"), skill=v.get("skill_vs_naive"), beats=v.get("beats_naive"),
                          brier=v.get("brier"), trained=v.get("trained_at"), rows=v.get("val_rows")))
    n_beat = sum(1 for i in items if i["beats"])
    last = max((str(i["trained"]) for i in items if i["trained"]), default=None)
    try:
        last_txt = to_local(last, "%d %b, %H:%M") if last else "-"
    except Exception:
        last_txt = str(last)[:16] if last else "-"
    ok_col = "#43e0a0" if n_beat == len(items) else "#ffd34d"
    _stat_cards([("Models in use", str(len(items)), "one per forecast metric", "#4d9fff", "#fff"),
                 ("Better than the naive guess", f"{n_beat} of {len(items)}", "naive = the value from 24 h ago", ok_col, ok_col),
                 ("Last trained (Karachi)", last_txt, "most recent champion", "#8b7cf6", "#fff")])

    dashboard.section("Champion model for each metric")
    cards = []
    for i in items:
        beats = bool(i["beats"])
        skill = safe_float(i["skill"], 0.0)
        name = LABELS.get(i["metric"], dashboard._pretty(i["metric"])).split(" (")[0]
        colour = "#43e0a0" if beats else "#ff6b78"
        badge = '<span class="bd ok">Beats naive</span>' if beats else '<span class="bd bad">Naive is served</span>'
        stat = lambda k, v: f'<div><small>{k}</small><br><b>{v}</b></div>'
        cards.append(
            f'<div class="card" style="--c:{colour};margin:0"><div style="display:flex;justify-content:space-between;align-items:center;gap:8px">'
            f'<b style="font-size:18px">{html.escape(name)}</b>{badge}</div>'
            f'<div style="color:#9fb0d6;margin:2px 0 12px">{html.escape(FAMILY_NAMES.get(str(i["family"]).lower(), dashboard._pretty(i["family"] or "-")))}</div>'
            f'<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:10px">{stat("RMSE", _num(i["rmse"]))}{stat("MAE", _num(i["mae"]))}{stat("R²", _num(i["r2"]))}</div>'
            f'<div style="margin-top:12px;font-size:20px;font-weight:700;color:{colour}">{"▲" if skill > 0 else "▼"} {abs(skill) * 100:.0f}% '
            f'<span style="font-size:13px;font-weight:400;color:#b6c2e0">vs naive</span></div>'
            f'<div class="dim" style="margin-top:8px;font-size:12px;color:#9fb0d6">Checked on {_num(i["rows"], 0)} unseen rows</div></div>')
    st.markdown('<div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(260px,1fr))">' + "".join(cards) + "</div>",
                unsafe_allow_html=True)

    s = [i for i in items if i["skill"] is not None and not pd.isna(i["skill"])]
    if s:
        dashboard.section("Skill against the naive baseline")
        st.caption("Above 0 the model is better than just repeating the value from 24 hours ago.")
        show_fig(_bar_card([LABELS.get(i["metric"], dashboard._pretty(i["metric"])).split(" (")[0] for i in s],
                           [i["skill"] for i in s], ["#43e0a0" if safe_float(i["skill"], 0.0) > 0 else "#ef5b5b" for i in s],
                           "Skill vs naive", "skill", zero_line=True))
    with st.expander("All numbers"):
        show_df(pd.DataFrame(items).rename(columns={"naive": "naive RMSE", "skill": "skill vs naive", "beats": "beats naive",
                                                      "rows": "validation rows"}))
    st.caption("A model replaces the current champion only if it scores at least 1% better on data the champion has "
               "never seen. Where the champion does not beat the naive baseline, the forecast agent serves the naive forecast.")


# ------------------------------------------------------------------ tab: EDA
def _tick_hours(f):
    f.update_xaxes(tickvals=[0, 6, 12, 18, 23], ticktext=["12 AM", "6 AM", "12 PM", "6 PM", "11 PM"], title=None)


def tab_eda():
    dashboard.page_head("EDA", "Explore how the weather and air quality behave over time")
    feats = get_table("weather_features")
    if feats is None or feats.empty:
        return empty("No data yet.")
    cols = [c for c in EDA_COLS if c in feats.columns]
    pick, per = st.columns([2, 3])
    metric = pick.selectbox("Metric", cols, format_func=lambda c: LABELS.get(c, c))
    days = per.select_slider("Period (days)", options=[14, 30, 90, 180, 365], value=90)
    accent = COLORS.get(metric, "#4d9fff")
    df = feats.sort_index()
    df = df[df.index >= df.index.max() - pd.Timedelta(days=days)].copy()
    df.index = local_index(df.index)
    s = df[metric]

    _stat_cards([("Average", f"{safe_float(s.mean()):.1f}", f"last {days} days", accent, "#fff"),
                 ("Lowest", f"{safe_float(s.min()):.1f}", "smallest hourly value", "#4d9fff", "#fff"),
                 ("Highest", f"{safe_float(s.max()):.1f}", "biggest hourly value", "#ef5b5b", "#fff"),
                 ("Std deviation", f"{safe_float(s.std()):.1f}", "how much it swings", "#8b7cf6", "#fff"),
                 ("Filled gaps", f"{100 * df['n_imputed'].gt(0).mean():.1f}%" if "n_imputed" in df else "-", "hours estimated, not measured", "#ffd34d", "#fff")])

    dashboard.section("Over time")
    f = go.Figure()
    f.add_trace(go.Scatter(x=s.index, y=s, name="Hourly", line=dict(color="rgba(184,194,204,.55)", width=1)))
    f.add_trace(go.Scatter(x=s.index, y=s.rolling(24, min_periods=12).mean(), name="24 h average", line=dict(color=accent, width=2.6),
                           fill="tozeroy" if s.min() >= 0 else None,
                           fillgradient=dict(type="vertical", colorscale=[[0, _rgba(accent, 0)], [1, _rgba(accent, .3)]]) if s.min() >= 0 else None))
    show_fig(layout(f, f"{LABELS.get(metric, metric)} over time", height=340))

    a, b = st.columns(2)
    with a:
        prof = s.groupby(s.index.hour).agg(["mean", lambda x: x.quantile(0.1), lambda x: x.quantile(0.9)])
        prof.columns = ["mean", "p10", "p90"]
        f = go.Figure()
        f.add_trace(go.Scatter(x=prof.index, y=prof["p90"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
        f.add_trace(go.Scatter(x=prof.index, y=prof["p10"], fill="tonexty", line=dict(width=0), fillcolor=_rgba(accent, .22), name="10-90% range"))
        f.add_trace(go.Scatter(x=prof.index, y=prof["mean"], name="Average", line=dict(color=accent, width=3, shape="spline")))
        _tick_hours(f)
        show_fig(layout(f, "A typical day (Karachi time)"))
    with b:
        h = px.histogram(s.dropna(), nbins=40, color_discrete_sequence=[accent])
        h.update_traces(marker_cornerradius=4)
        h.update_layout(showlegend=False, xaxis_title=None, yaxis_title=None, bargap=0.08)
        show_fig(layout(h, "How often each value occurs"))

    dashboard.section("Month by month")
    full = feats.copy()
    full.index = local_index(full.index)
    m = full[metric].groupby(full.index.strftime("%Y-%m")).agg(["mean", "min", "max"]).reset_index()
    m.columns = ["month", "mean", "min", "max"]
    f = go.Figure()
    f.add_trace(go.Bar(x=m["month"], y=m["mean"], name="Average", marker=dict(color=_rgba(accent, .85), cornerradius=6)))
    f.add_trace(go.Scatter(x=m["month"], y=m["max"], name="Highest", mode="markers", marker=dict(color="#ffd34d", size=9, line=dict(color="#fff", width=1))))
    f.update_layout(bargap=0.4)
    show_fig(layout(f, "Average and highest value per month (all history)"))

    dashboard.section("How the metrics relate")
    st.caption("Blue = rise together, red = one rises when the other falls. Values near 0 mean no link.")
    corr = df[cols].corr()
    heat = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
    heat.update_layout(coloraxis_colorbar=dict(thickness=12, len=.8))
    show_fig(layout(heat, "Correlation", height=460))

    raw = get_table("raw_observations")
    if raw is not None and "aqi_source" in raw.columns:
        dashboard.section("Where the AQI numbers come from")
        r = raw.copy()
        r.index = local_index(r.index)
        cnt = r.groupby([r.index.strftime("%Y-%m"), "aqi_source"]).size().rename("hours").reset_index()
        cnt.columns = ["month", "source", "hours"]
        bars = px.bar(cnt, x="month", y="hours", color="source", color_discrete_sequence=["#4d9fff", "#ffb347", "#43e0a0", "#b57bff"])
        bars.update_traces(marker_cornerradius=4)
        bars.update_layout(xaxis_title=None, yaxis_title=None, legend_title_text=None)
        show_fig(layout(bars, "AQI source per month"))
        st.caption("History comes from Open-Meteo; from the day the hourly job started, AQICN (the Karachi US Consulate "
                   "station) is the first choice. A change of source can look like a change in the air.")


# ------------------------------------------------------------------ tab: explainability
def tab_explain():
    dashboard.page_head("Explainability", "Why the models predict what they predict")
    ex = get_rows("explanations")
    if ex is None or ex.empty:
        return empty("Explanations are created by `python -m src.explain` (also run by the daily training job).")
    ex = ex.sort_values("time")
    ex = ex[ex["run_id"] == ex.iloc[-1]["run_id"]]  # newest run only
    metrics = sorted(ex["metric"].unique())
    _stat_cards([("Generated (Karachi)", to_local(ex["time"].max(), "%d %b, %H:%M"), "for the champion models", "#4d9fff", "#fff"),
                 ("Metrics explained", str(len(metrics)), ", ".join(LABELS.get(m, m).split(" (")[0] for m in metrics), "#8b7cf6", "#fff"),
                 ("Methods", "SHAP · LIME", "overall view and the latest forecast", "#43e0a0", "#fff")])
    name_of = lambda c: LABELS.get(c, c).split(" (")[0]
    st.markdown('<style>.st-key-explain_metric{align-self:center;margin-left:auto;margin-right:auto;width:fit-content}</style>', unsafe_allow_html=True)
    try:      # a row of buttons instead of a dropdown
        metric = st.segmented_control("Metric", metrics, default=metrics[0], format_func=name_of, label_visibility="collapsed",
                                      key="explain_metric")
    except AttributeError:      # older Streamlit
        metric = st.radio("Metric", metrics, format_func=name_of, horizontal=True, label_visibility="collapsed", key="explain_metric")
    metric = metric or metrics[0]
    nice = lambda names: [str(n).replace("_", " ") for n in names]
    a, b = st.columns(2)
    with a:
        s = ex[(ex["method"] == "shap") & (ex["metric"] == metric)].sort_values("value").tail(15)
        if len(s):
            f = go.Figure(go.Bar(x=s["value"], y=nice(s["feature"]), orientation="h", marker=dict(color="#4d9fff", cornerradius=5),
                                 hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
            f.update_layout(showlegend=False, bargap=0.35)
            show_fig(layout(f, "SHAP: what the model relies on most", "", 480))
            st.markdown('<div class="card" style="--c:#4d9fff"><b>How to read it</b><br><small style="white-space:nowrap">'
                        'A longer bar means that input matters more to the forecast.</small></div>', unsafe_allow_html=True)
    with b:
        s = ex[(ex["method"] == "lime") & (ex["metric"] == metric)].copy()
        if len(s):
            s = s.reindex(s["value"].abs().sort_values().index).tail(12)
            f = go.Figure(go.Bar(x=s["value"], y=nice(s["feature"]), orientation="h",
                                 marker=dict(color=["#43e0a0" if safe_float(v, 0.0) > 0 else "#ef5b5b" for v in s["value"]], cornerradius=5),
                                 hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
            f.update_layout(showlegend=False, bargap=0.35)
            f.add_vline(x=0, line_color="#9fb0d6", line_width=1)
            show_fig(layout(f, "LIME: why the latest forecast looks like this", "", 480))
            st.markdown('<div class="card" style="--c:#43e0a0"><b>How to read it</b><br><small style="white-space:nowrap">'
                        'Green pushes the forecast up, red pushes it down.</small></div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ tab: forecast vs actual
VS_METRICS = ["aqi", "temperature", "precipitation", "humidity", "uv_index", "wind_speed"]


def _parse_utc(series):
    """Times to naive UTC. The ledger mixes '2026-12-12 18:00:00.000000' and '2026-12-24 10:00:00', so each value is parsed on its own."""
    try:
        out = pd.to_datetime(series, format="ISO8601", utc=True, errors="coerce")
    except (ValueError, TypeError):
        out = pd.to_datetime(series.astype(str), format="mixed", utc=True, errors="coerce")
    return out.dt.tz_localize(None)


def _vs_pairs(ledger, feats, metric):
    """One row per target hour: the forecast that was issued ~24 h before it, and what was really measured."""
    d = ledger[ledger["metric"] == metric].copy()
    if "kind" in d.columns and (d["kind"] == "forecast").any():
        d = d[d["kind"] == "forecast"]
    d["target"] = _parse_utc(d["target_time"])
    d["issued"] = _parse_utc(d["time"])
    d["forecast"] = pd.to_numeric(d["forecast"], errors="coerce")
    d = d.dropna(subset=["target", "issued", "forecast"])
    d["horizon"] = (d["target"] - d["issued"]) / pd.Timedelta(hours=1)
    d = d[(d["horizon"] >= 20) & (d["horizon"] <= 25)]          # the 24-hours-ahead forecast of each hour
    d = d.sort_values("horizon").drop_duplicates("target", keep="last").set_index("target").sort_index()
    act = feats[metric]
    act = act[~act.index.duplicated(keep="last")].sort_index()
    d["actual"] = act.reindex(d.index).values
    d["naive"] = act.reindex(d.index - pd.Timedelta(hours=24)).values   # the value from 24 h before = naive guess
    return d[["forecast", "actual", "naive"]].dropna(subset=["actual"])


def tab_vs_actual():
    dashboard.page_head("Forecast vs actual", "What was forecast 24 hours ahead, compared with what really happened")
    st.markdown(dashboard.LOG_CSS, unsafe_allow_html=True)
    ledger, feats = get_rows("forecast_ledger"), get_table("weather_features")
    if ledger is None or ledger.empty or feats is None or feats.empty:
        return empty("Not enough saved forecasts yet. This page fills up as hourly runs save forecasts and the real values arrive.")
    metrics = [m for m in VS_METRICS if m in set(ledger["metric"]) and m in feats.columns]
    if not metrics:
        return empty("The forecast ledger has no rows for these metrics yet.")

    c1, c2 = st.columns([3, 2])
    name_of = lambda c: LABELS.get(c, c).split(" (")[0]
    metric = c1.selectbox("Metric", metrics, format_func=name_of, key="vs_metric")
    days = c2.select_slider("Period (days)", options=[1, 3, 7, 14, 30], value=7, key="vs_days")

    d = _vs_pairs(ledger, feats, metric)
    if d.empty:
        kinds = ", ".join(sorted(map(str, ledger["kind"].unique()))) if "kind" in ledger.columns else "-"
        return empty(f"No forecast has a measured value yet (ledger rows: {len(ledger)}, kinds: {kinds}). "
                     "Forecasts need 24 hours before they can be compared with reality.")
    d = d[d.index >= d.index.max() - pd.Timedelta(days=days)]
    err = d["forecast"] - d["actual"]
    mae, rmse = float(err.abs().mean()), float(np.sqrt((err ** 2).mean()))
    nv = d.dropna(subset=["naive"])
    mae_naive = float((nv["naive"] - nv["actual"]).abs().mean()) if len(nv) else float("nan")
    skill = 1 - mae / mae_naive if mae_naive and np.isfinite(mae_naive) and mae_naive > 0 else float("nan")
    accent = COLORS.get(metric, "#4d9fff")
    unit = LABELS[metric].split("(")[1].rstrip(")") if "(" in LABELS[metric] else ""
    skill_col = "#43e0a0" if np.isfinite(skill) and skill > 0 else "#ef5b5b"
    _stat_cards([("Hours compared", str(len(d)), f"last {days} day(s)", "#4d9fff", "#fff"),
                 ("Average error (MAE)", f"{mae:.2f}", unit or "same unit as the metric", accent, "#fff"),
                 ("RMSE", f"{rmse:.2f}", "big misses count more", "#8b7cf6", "#fff"),
                 ("Better than naive", f"{skill * 100:+.0f}%" if np.isfinite(skill) else "-",
                  f"naive error {mae_naive:.2f}" if np.isfinite(mae_naive) else "naive = value from 24 h before",
                  skill_col, skill_col)])

    x = local_index(d.index)
    f = go.Figure()
    f.add_trace(go.Scatter(x=x, y=d["actual"], name="Actual", mode="lines", connectgaps=False,
                           line=dict(color="#e8eefc", width=2.6), hovertemplate="%{y:.1f} " + unit + "<extra>Actual</extra>"))
    f.add_trace(go.Scatter(x=x, y=d["forecast"], name="Forecast (24 h ahead)", mode="lines", connectgaps=False,
                           line=dict(color=accent, width=2.6, dash="dash"), hovertemplate="%{y:.1f} " + unit + "<extra>Forecast</extra>"))
    layout(f, f"{name_of(metric)}: forecast vs actual", unit, height=380)
    f.update_xaxes(dtick=None, tickformat="%d %b %H:%M")
    show_fig(f)

    a, b = st.columns(2)
    with a:
        e = go.Figure(go.Bar(x=x, y=err, marker=dict(color=["#ef5b5b" if v > 0 else "#4d9fff" for v in err], cornerradius=3),
                             hovertemplate="%{y:+.2f} " + unit + "<extra>error</extra>"))
        e.update_layout(showlegend=False, bargap=0.2)
        e.add_hline(y=0, line_color="#9fb0d6", line_width=1)
        show_fig(layout(e, "Error per hour (forecast minus actual)", unit))
        st.caption("Red = forecast too high, blue = forecast too low.")
    with b:
        lim = [float(min(d["actual"].min(), d["forecast"].min())), float(max(d["actual"].max(), d["forecast"].max()))]
        s = go.Figure()
        s.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(color="#9fb0d6", dash="dot", width=1.5), hoverinfo="skip", showlegend=False))
        s.add_trace(go.Scatter(x=d["actual"], y=d["forecast"], mode="markers", showlegend=False,
                               marker=dict(size=7, color=_rgba(accent, .75), line=dict(color="#fff", width=.5)),
                               hovertemplate="actual %{x:.1f}, forecast %{y:.1f}<extra></extra>"))
        s.update_xaxes(title=dict(text="Actual", font=dict(size=12, color="#9fb0d6")))
        s.update_layout(hovermode="closest")
        show_fig(layout(s, "Forecast against actual", "Forecast"))
        st.caption("Points on the dotted line are perfect forecasts.")

    with st.expander("Hour by hour table"):
        t = d.copy()
        t.index = local_index(t.index).strftime("%d %b %H:%M")
        t["error"] = t["forecast"] - t["actual"]
        show_df(t.reset_index().rename(columns={"target": "hour (Karachi)"}).round(2).iloc[::-1])
    st.caption("Each hour is compared with the forecast that was issued about 24 hours earlier. "
               "Naive = simply repeating the value from 24 hours before.")


# ------------------------------------------------------------------ city map (AQI / temperature over Karachi)
MAP_AREAS = {   # name: (lat, lon). The city centre (Saddar) is the pipeline's own marker.
    "Clifton": (24.8138, 67.0300), "DHA": (24.8000, 67.0600),
    "Korangi": (24.8300, 67.1300), "Malir": (24.8900, 67.2000), "Gadap": (25.1000, 67.2000),
    "Gulshan": (24.9200, 67.0900), "North Nazimabad": (24.9400, 67.0400), "Orangi": (24.9500, 66.9900),
    "Keamari": (24.8300, 66.9800), "Port Qasim": (24.7800, 67.3400),
}
CITY = (24.8607, 67.0011)
AQI_BANDS = [(50, "Good", "#2ecc71"), (100, "Moderate", "#f1d12e"), (150, "Unhealthy for sensitive groups", "#ff8a1f"),
             (200, "Unhealthy", "#ef3b2c"), (300, "Very unhealthy", "#8e3a9d"), (10_000, "Hazardous", "#6a1b9a")]
AQI_STOPS = [(0, "#2ecc71"), (50, "#2ecc71"), (100, "#f1d12e"), (150, "#ff8a1f"), (200, "#ef3b2c"), (300, "#8e3a9d"), (400, "#6a1b9a")]
TEMP_STOPS = [(10, "#3b82f6"), (20, "#22c5c2"), (28, "#facc15"), (35, "#f97316"), (45, "#dc2626")]
MAP_BOX = (66.88, 67.50, 24.68, 25.22)     # west, east, south, north of the heat overlay


def _aqi_band(v):
    for top, name, colour in AQI_BANDS:
        if v <= top:
            return name, colour
    return AQI_BANDS[-1][1], AQI_BANDS[-1][2]


def _rgb(hex_colour):
    h = hex_colour.lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)]


def _ramp(stops, v):
    """Smooth colour for a value (numpy array in, array of R,G,B out)."""
    xs = [s[0] for s in stops]
    cols = np.array([_rgb(s[1]) for s in stops], dtype=float)
    v = np.clip(v, xs[0], xs[-1])
    return np.stack([np.interp(v, xs, cols[:, i]) for i in range(3)], axis=-1)


def _temp_colour(t):
    r, g, b = (int(round(c)) for c in _ramp(TEMP_STOPS, np.array(float(t))))
    return f"#{r:02x}{g:02x}{b:02x}"


def _png_uri(rgba):
    import base64
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(rgba.astype("uint8"), "RGBA").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _heat_image(lat, lon, vals, stops):
    """Smooth heat-map picture: every pixel gets the distance-weighted value of the points, glowing out from them."""
    w, e, s, n = MAP_BOX
    size = 340
    glat, glon = np.meshgrid(np.linspace(n, s, size), np.linspace(w, e, size), indexing="ij")
    k = np.cos(np.deg2rad(24.9))
    d2 = ((glon[..., None] - np.asarray(lon)) * k) ** 2 + (glat[..., None] - np.asarray(lat)) ** 2 + 1e-7
    wgt = 1.0 / d2 ** 1.3
    v = (wgt * np.asarray(vals, dtype=float)).sum(-1) / wgt.sum(-1)
    alpha = 0.62 * np.exp(-(np.sqrt(d2.min(-1)) / 0.10) ** 2)            # fades out away from the points
    rgba = np.dstack([_ramp(stops, v), alpha * 255])
    return _png_uri(rgba)


@st.cache_data(ttl=1800, show_spinner=False)
def _map_points():
    """Current AQI and temperature at each area (Open-Meteo, no key needed). Cached for 30 minutes."""
    import requests
    names = list(MAP_AREAS)
    lat = ",".join(str(MAP_AREAS[n][0]) for n in names)
    lon = ",".join(str(MAP_AREAS[n][1]) for n in names)
    aq = requests.get("https://air-quality-api.open-meteo.com/v1/air-quality", timeout=20,
                      params=dict(latitude=lat, longitude=lon, current="us_aqi", timezone="UTC")).json()
    wx = requests.get("https://api.open-meteo.com/v1/forecast", timeout=20,
                      params=dict(latitude=lat, longitude=lon, current="temperature_2m,relative_humidity_2m", timezone="UTC")).json()
    aq, wx = (aq if isinstance(aq, list) else [aq]), (wx if isinstance(wx, list) else [wx])
    rows = []
    for n, a, w in zip(names, aq, wx):
        rows.append(dict(area=n, lat=MAP_AREAS[n][0], lon=MAP_AREAS[n][1],
                         aqi=(a.get("current") or {}).get("us_aqi"), temp=(w.get("current") or {}).get("temperature_2m"),
                         humidity=(w.get("current") or {}).get("relative_humidity_2m")))
    return pd.DataFrame(rows)


def city_map(feats, fc):
    dashboard.section("Karachi weather and air quality map")
    mode = st.radio("Map layer", ["AQI", "Temperature"], horizontal=True, label_visibility="collapsed", key="map_mode")
    try:
        pts = _map_points().copy()
    except Exception as e:
        return empty(f"The map could not load live area data right now ({type(e).__name__}). Try again in a few minutes.")
    # the city marker uses the pipeline's own latest measured values, the areas use the live grid values
    city_aqi = city_temp = None
    if feats is not None and not feats.empty:
        last = feats.sort_index().iloc[-1]
        city_aqi, city_temp = safe_float(last.get("aqi"), None), safe_float(last.get("temperature"), None)
    if city_aqi is None and fc is not None and not fc.empty:
        city_aqi, city_temp = safe_float(fc["aqi"].iloc[0], None), safe_float(fc["temperature"].iloc[0], None)

    col = "aqi" if mode == "AQI" else "temp"
    pts = pts.dropna(subset=[col])
    if pts.empty:
        return empty("No live values for the map right now.")
    unit = "AQI " if col == "aqi" else ""
    suffix = "" if col == "aqi" else "°C"
    stops = AQI_STOPS if col == "aqi" else TEMP_STOPS
    colour_of = (lambda v: _aqi_band(v)[1]) if col == "aqi" else _temp_colour
    pts["colour"] = pts[col].map(colour_of)
    pts["label"] = pts["area"] + "<br>" + unit + pts[col].round(0).astype(int).astype(str) + suffix
    cv = city_aqi if col == "aqi" else city_temp
    short = {"Unhealthy for sensitive groups": "Sensitive groups"}

    new_api = hasattr(go, "Scattermap")
    Scatter = go.Scattermap if new_api else go.Scattermapbox
    w, e, s, n = MAP_BOX
    layers = []
    heat_ok = True
    try:
        lat_all, lon_all, val_all = list(pts["lat"]), list(pts["lon"]), list(pts[col])
        if cv is not None:
            lat_all, lon_all, val_all = lat_all + [CITY[0]], lon_all + [CITY[1]], val_all + [cv]
        layers.append(dict(below="traces", sourcetype="image", source=_heat_image(lat_all, lon_all, val_all, stops),
                           coordinates=[[w, n], [e, n], [e, s], [w, s]], opacity=0.9))
    except Exception:       # no Pillow / numpy problem: fall back to simple glowing circles
        heat_ok = False

    fig = go.Figure()
    if not heat_ok:
        for size, alpha in ((110, .14), (70, .20), (38, .30)):
            fig.add_trace(Scatter(lat=pts["lat"], lon=pts["lon"], mode="markers", hoverinfo="skip", showlegend=False,
                                  marker=dict(size=size, color=[_rgba(c, alpha) for c in pts["colour"]])))
    # labels alternate above / below their dot (two traces: the map allows one text position per trace)
    pts = pts.reset_index(drop=True)
    for position, part in (("top center", pts[pts.index % 2 == 0]), ("bottom center", pts[pts.index % 2 == 1])):
        if part.empty:
            continue
        fig.add_trace(Scatter(lat=part["lat"], lon=part["lon"], mode="markers+text", showlegend=False, text=part["label"],
                              textposition=position, textfont=dict(color="#ffffff", size=12),
                              marker=dict(size=10, color=list(part["colour"])), hovertemplate="%{text}<extra></extra>"))
    if cv is not None:
        band = short.get(_aqi_band(cv)[0], _aqi_band(cv)[0]) if col == "aqi" else ""
        txt = f"Karachi<br>{unit}{cv:.0f}{suffix}" + (f"<br>({band})" if band else "")
        fig.add_trace(Scatter(lat=[CITY[0]], lon=[CITY[1]], mode="markers", hoverinfo="skip", showlegend=False,
                              marker=dict(size=24, color="#ffffff")))
        fig.add_trace(Scatter(lat=[CITY[0]], lon=[CITY[1]], mode="markers+text", showlegend=False, text=[txt],
                              textposition="top center", textfont=dict(color="#ffffff", size=14),
                              hoverinfo="skip", marker=dict(size=16, color=colour_of(cv))))
    view = dict(center=dict(lat=24.89, lon=67.12), zoom=10.2, style="carto-darkmatter", layers=layers)
    fig.update_layout(**({"map": view} if new_api else {"mapbox": view}), height=600, margin=dict(l=0, r=0, t=0, b=0),
                      showlegend=False, paper_bgcolor="rgba(0,0,0,0)")
    cfg = {"displayModeBar": False}
    try:
        st.plotly_chart(fig, width="stretch", config=cfg)
    except Exception:
        st.plotly_chart(fig, use_container_width=True, config=cfg)

    if col == "aqi":
        st.markdown('<div style="height:12px;border-radius:7px;max-width:520px;background:linear-gradient(90deg,#2ecc71,#f1d12e,#ff8a1f,#ef3b2c,#8e3a9d,#6a1b9a)"></div>'
                    '<div style="display:flex;justify-content:space-between;max-width:520px;font-size:12px;color:#b6c2e0;margin-top:4px">'
                    '<span>Good</span><span>Moderate</span><span>Unhealthy</span><span>Very unhealthy</span><span>Hazardous</span></div>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<div style="height:12px;border-radius:7px;max-width:520px;background:linear-gradient(90deg,#3b82f6,#22c5c2,#facc15,#f97316,#dc2626)"></div>'
                    '<div style="display:flex;justify-content:space-between;max-width:520px;font-size:12px;color:#b6c2e0;margin-top:4px">'
                    '<span>10°C</span><span>20°C</span><span>28°C</span><span>35°C</span><span>45°C</span></div>', unsafe_allow_html=True)
    st.caption("Area values are live model data from Open-Meteo (about 10 km grid, so close neighbours can look alike). "
               "The Karachi marker is the pipeline's latest measured value.")


# ------------------------------------------------------------------ page
sync_on_reload(force=False)

ui.setup()


def page_home():
    dashboard.home(get_table("forecasts"), get_table("weather_features"), get_state(), get_rows("weather_reports"))
    safe(lambda: city_map(get_table("weather_features"), get_table("forecasts")))


def page_alerts():
    dashboard.alerts(get_state())


def page_reports():
    dashboard.reports(get_rows("weather_reports"), get_table("forecasts"), get_state())


def page_settings():
    if st.button("Refresh data"):
        st.cache_data.clear()
        sync_on_reload(force=True)
        st.rerun()
    st.caption(st.session_state.get("last_sync_status", ""))
    st.caption(f"Data source: {store.BACKEND}. Data is cached for {TTL // 60} minutes. Times are Karachi time.")

    dashboard.section("Appearance")
    st.caption("Pick a background colour for the whole dashboard. It stays when you refresh this page.")
    ui.theme_picker()


VIEWS = {
    "🏠 Dashboard": page_home,
    "🔔 Alerts": page_alerts,
    "📄 Reports": page_reports,
    "📈 Forecast details": tab_forecast,
    "🎯 Forecast vs actual": tab_vs_actual,
    "🤖 Agent logs": tab_agents,
    "🌊 Drift": tab_drift,
    "⚠️ Failures": tab_failures,
    "🧠 Models": tab_models,
    "🔍 EDA": tab_eda,
    "💡 Explainability": tab_explain,
    "⚙️ Settings": page_settings,
}
with st.sidebar:
    st.markdown("## ☁️ WeatherSense AI")
    st.caption("Karachi, Pakistan")
    view = st.session_state.get("view", next(iter(VIEWS)))
    for name in VIEWS:
        st.button(name, key=f"nav-{name}", width="stretch", type="primary" if name == view else "secondary",
                  on_click=st.session_state.__setitem__, args=("view", name))
    dashboard.status(get_table("forecasts"))
if view not in list(VIEWS)[:11]:  # Dashboard and Alerts draw their own headers
    st.subheader(view)
safe(VIEWS[view])