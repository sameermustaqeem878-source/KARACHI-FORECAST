"""Karachi 24-hour weather and air-quality forecast dashboard.

Run locally:   streamlit run app/streamlit_app.py
Deployed on:   Streamlit Community Cloud (secrets HOPSWORKS_API_KEY / HOPSWORKS_PROJECT)
Data comes from the Hopsworks Feature Store (or local CSVs when STORE_BACKEND=local).
"""
import json
import math
import os
import sys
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
    if not force and already_checked and not _is_data_stale():
        return

    st.session_state["auto_synced_on_load"] = True
    try:
        with st.spinner("Fetching latest weather, AQI, and forecast data..."):
            run_hourly.main()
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
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False, "scrollZoom": False})
    except Exception:
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False, "scrollZoom": False})


def show_df(df, **kw):
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kw)
    except Exception:
        st.dataframe(df, use_container_width=True, hide_index=True, **kw)


def local_index(idx):
    return pd.DatetimeIndex(idx).tz_localize("UTC").tz_convert(PKT)


def local_col(s):
    return pd.to_datetime(s).dt.tz_localize("UTC").dt.tz_convert(PKT).dt.strftime("%d %b %H:%M")


def layout(fig, title, unit="", height=300):
    fig.update_layout(
        title=title,
        yaxis_title=unit,
        height=height,
        margin=dict(l=10, r=10, t=45, b=10),
        legend=dict(orientation="h", y=-0.2),
        hovermode="x unified",
    )
    return fig


def safe(fn):
    try:
        fn()
    except Exception as e:  # one broken tab must not take the whole dashboard down
        st.error(f"This tab failed: {type(e).__name__}: {e}")


def empty(msg):
    st.info(msg)


# ------------------------------------------------------------------ tab: forecast
def fig_metric(fc, obs, col, color):
    f = go.Figure()
    if obs is not None and col in obs.columns:
        s_obs = hourly_series(obs[col])
        if not s_obs.empty:
            f.add_trace(
                go.Scatter(
                    x=local_index(s_obs.index),
                    y=s_obs,
                    name="observed",
                    mode="lines+markers",  # markers keep a lone hour visible
                    connectgaps=False,
                    line=dict(color="#9aa0a6", width=1.6),
                    marker=dict(size=4),
                )
            )
    s_fc = hourly_series(fc[col])
    if not s_fc.empty:
        f.add_trace(
            go.Scatter(
                x=local_index(s_fc.index),
                y=s_fc,
                name="forecast",
                mode="lines+markers",
                connectgaps=False,
                line=dict(color=color, width=2.6),
                marker=dict(size=4),
            )
        )
    return layout(
        f,
        LABELS[col].split(" (")[0],
        LABELS[col].split("(")[1].rstrip(")") if "(" in LABELS[col] else "",
    )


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
                marker_color=COLORS["precipitation"],
            )
        )
    if not s_prob.empty:
        f.add_trace(
            go.Scatter(
                x=local_index(s_prob.index),
                y=s_prob,
                name="rain probability (%)",
                yaxis="y2",
                mode="lines+markers",
                connectgaps=False,
                line=dict(color="#e45756", width=2.2),
                marker=dict(size=4),
            )
        )
    f.update_layout(yaxis2=dict(overlaying="y", side="right", range=[0, 100], title="%"))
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
            mode="lines+markers",
            connectgaps=False,
            text=[compass(safe_int(d, 0)) if pd.notna(d) else "" for d in dirs],
            name="direction",
            line=dict(color=COLORS["wind_direction"], width=2.0),
            marker=dict(size=4),
        )
    )
    f.update_yaxes(tickvals=[0, 90, 180, 270, 360], ticktext=["N", "E", "S", "W", "N"], range=[0, 360])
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
    st.caption(
        f"Forecast for the next 24 hours · issued {to_local(issued, '%a %d %b, %H:%M')} · "
        f"based on data up to {to_local(data_until, '%H:%M')} (Karachi time)"
    )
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
        r = reports.iloc[-1]
        st.subheader(str(r["headline"]))
        for para in str(r["body"]).split("\n\n"):
            st.write(para)
        st.caption(
            f"Report written {to_local(r['time'], '%a %d %b, %H:%M')} · trigger: {r['trigger_type']} · "
            f"written by: {'AI (Groq)' if r['generated_by'] == 'llm' else 'template fallback'}"
        )
    else:
        empty("No weather report yet.")

    # active alerts
    active = sorted(state.get("active_alerts", {}).values(), key=lambda a: -LEVEL_RANK.get(a["level"], 0))
    st.markdown("#### Active alerts")
    if not active:
        st.success("No active alerts for the next 24 hours.")
    for a in active:
        box = st.error if LEVEL_RANK.get(a["level"], 0) >= 3 else st.warning if a["level"] == "warning" else st.info
        box(
            f"**{a['label']}** ({a['level']}) · peak {a['peak']} · "
            f"{to_local(a['first'], '%a %H:%M')} to {to_local(a['last'], '%a %H:%M')}"
        )
        t = a.get("texts", {})
        with st.expander("What to do"):
            st.write(f"**General public:** {t.get('public', '')}")
            st.write(f"**Sensitive groups:** {t.get('sensitive_groups', '')}")
            st.write(f"**Outdoor workers:** {t.get('outdoor_workers', '')}")

    # summary numbers
    st.markdown("#### Next 24 hours at a glance")
    c = st.columns(6)
    c[0].metric("AQI (peak)", f"{safe_float(fc['aqi'].max()):.0f}")
    c[1].metric(
        "Temperature",
        f"{safe_float(fc['temperature'].max()):.0f}°C",
        f"low {safe_float(fc['temperature'].min()):.0f}°C",
        delta_color="off",
    )
    c[2].metric(
        "Rain total",
        f"{safe_float(fc['precipitation'].sum()):.1f} mm",
        f"max chance {safe_float(fc['rain_probability'].max()):.0f}%",
        delta_color="off",
    )
    c[3].metric("Humidity (avg)", f"{safe_float(fc['humidity'].mean()):.0f}%")
    c[4].metric("UV (peak)", f"{safe_float(fc['uv_index'].max()):.1f}")
    c[5].metric(
        "Wind",
        f"{safe_float(fc['wind_speed'].max()):.0f} km/h",
        f"from {compass(safe_int(fc['wind_direction'].iloc[0], 0))}",
        delta_color="off",
    )

    forecast_charts(fc, obs)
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
    state = get_state()
    c = st.columns(3)
    c[0].metric("Agent runs so far", safe_int(state.get("run_count", 0)))
    c[1].metric("Last run (Karachi)", to_local(state["last_run"], "%d %b %H:%M") if state.get("last_run") else "-")
    ok = state.get("last_results", {})
    c[2].metric("Last run result", "all agents ok" if ok and all(ok.values()) else ("some failed" if ok else "-"))

    st.markdown("#### Alerts")
    alerts = get_rows("alerts")
    if alerts is None or alerts.empty:
        empty("No alerts yet.")
    else:
        a = alerts.sort_values("time", ascending=False).copy()
        a["time"] = local_col(a["time"])
        aud = st.radio("Audience", ["all", "public", "sensitive_groups", "outdoor_workers", "team"], horizontal=True)
        if aud != "all":
            a = a[a["audience"] == aud]
        show_df(a[["time", "event", "alert_group", "level", "label", "audience", "text", "generated_by"]].head(200))

    st.markdown("#### Agent decisions")
    act = get_rows("agent_activity")
    if act is None or act.empty:
        empty("No agent activity yet.")
    else:
        agents = ["all"] + sorted(act["agent"].unique())
        pick = st.selectbox("Agent", agents)
        d = act.sort_values("time", ascending=False).copy()
        if pick != "all":
            d = d[d["agent"] == pick]
        d["time"] = local_col(d["time"])
        show_df(d[["time", "agent", "decision", "detail"]].head(300))

    st.markdown("#### LLM calls")
    calls = get_rows("agent_call_log")
    if calls is None or calls.empty:
        empty("No LLM calls logged yet.")
    else:
        d = calls.sort_values("time", ascending=False).copy()
        d["when"] = local_col(d["time"])
        show_df(d[["when", "agent", "model", "status", "latency_ms", "attempt"]].head(200))
        with st.expander("Show prompt and response of the latest calls"):
            for _, r in d.head(5).iterrows():
                st.markdown(f"**{r['when']} · {r['agent']} · {r['status']} · {safe_float(r['latency_ms']):.0f} ms**")
                st.code(str(r["prompt"])[:1500], language=None)
                st.code(str(r["response"])[:1500] or "(no response)", language=None)


# ------------------------------------------------------------------ tab: drift
def tab_drift():
    dm = get_state().get("drift_metrics")
    if not dm:
        empty("The Drift Agent has not run yet.")
    else:
        st.caption(f"Last check: {to_local(dm['checked_at'], '%a %d %b, %H:%M')} (Karachi time)")
        c = st.columns(2)
        c[0].metric("Data drift", "DETECTED" if dm["data_drift"] else "none")
        c[1].metric("Model drift", "DETECTED" if dm["model_drift"] else "none")

        st.markdown(f"#### Data drift: last {drift_cfg.LIVE_DAYS} days vs the {drift_cfg.REF_DAYS} days before")
        d = pd.DataFrame(dm["data"]).T.rename_axis("feature").reset_index()
        f = go.Figure(
            go.Bar(
                x=d["feature"],
                y=d["psi"],
                marker_color=[
                    "#c0392b" if safe_float(v, 0.0) > drift_cfg.PSI_THRESHOLD else "#7f8c8d" for v in d["psi"]
                ],
            )
        )
        f.add_hline(y=drift_cfg.PSI_THRESHOLD, line_dash="dash", annotation_text="threshold")
        show_fig(layout(f, "PSI per feature (higher = more different)", "PSI"))
        show_df(d)
        st.caption(f"Data drift = at least {drift_cfg.MIN_FEATURES_DRIFTED} features above PSI {drift_cfg.PSI_THRESHOLD}.")

        st.markdown("#### Model drift: recent forecast error vs validation error")
        if dm["model"]:
            m = pd.DataFrame(dm["model"]).T.rename_axis("metric").reset_index()
            f = go.Figure(
                go.Bar(
                    x=m["metric"],
                    y=m["ratio"],
                    marker_color=[
                        "#c0392b" if safe_float(v, 0.0) > drift_cfg.MODEL_MAE_RATIO else "#7f8c8d" for v in m["ratio"]
                    ],
                )
            )
            f.add_hline(y=drift_cfg.MODEL_MAE_RATIO, line_dash="dash", annotation_text="threshold")
            show_fig(layout(f, "Recent MAE / validation MAE", "ratio"))
            show_df(m)
        else:
            empty("Not enough saved forecasts with known outcomes yet (needs 24+ hours of history).")

    st.markdown("#### Drift events")
    log = get_rows("drift_log")
    if log is None or log.empty:
        empty("No drift events logged yet.")
    else:
        d = log.sort_values("time", ascending=False).copy()
        d["time"] = local_col(d["time"])
        show_df(d[["time", "metric", "drift_type", "score", "threshold", "action"]].head(300))


# ------------------------------------------------------------------ tab: failures
def tab_failures():
    calls, fails = get_rows("agent_call_log"), get_rows("failure_log")
    c = st.columns(4)
    if calls is not None and not calls.empty:
        okc = calls[calls["status"] == "ok"]
        c[0].metric("LLM calls", len(calls))
        c[1].metric("Success rate", f"{100 * len(okc) / len(calls):.0f}%")
        c[2].metric("Median latency", f"{safe_float(okc['latency_ms'].median()):.0f} ms" if len(okc) else "-")
    c[3].metric("Failures logged", 0 if fails is None else len(fails))

    st.markdown("#### Failed agent calls")
    if fails is None or fails.empty:
        st.success("No failures logged.")
        return
    d = fails.sort_values("time", ascending=False).copy()
    d["time"] = local_col(d["time"])
    by = d.groupby("agent").size().rename("failures").reset_index()
    show_fig(layout(go.Figure(go.Bar(x=by["agent"], y=by["failures"], marker_color="#c0392b")), "Failures per agent"))
    show_df(d[["time", "agent", "model", "error", "latency_ms"]].head(300))


# ------------------------------------------------------------------ tab: models
def tab_models():
    ch = get_champions()
    if not ch:
        return empty("No trained models yet.")
    rows = []
    for k, v in ch.items():
        rows.append(
            {
                "metric": k,
                "model": v.get("family"),
                "RMSE": v.get("rmse"),
                "MAE": v.get("mae"),
                "R2": v.get("r2"),
                "naive RMSE": v.get("naive_rmse"),
                "skill vs naive": v.get("skill_vs_naive"),
                "beats naive": v.get("beats_naive"),
                "brier": v.get("brier"),
                "trained": v.get("trained_at"),
                "validation rows": v.get("val_rows"),
            }
        )
    d = pd.DataFrame(rows)
    st.markdown("#### Champion model for each metric")
    show_df(d)
    s = d.dropna(subset=["skill vs naive"])
    if len(s):
        f = go.Figure(
            go.Bar(
                x=s["metric"],
                y=s["skill vs naive"],
                marker_color=["#2a9d8f" if safe_float(v, 0.0) > 0 else "#c0392b" for v in s["skill vs naive"]],
            )
        )
        show_fig(layout(f, "Skill vs the naive baseline (value from 24 h ago); above 0 = better than naive", "skill"))
    st.caption(
        "A model replaces the current champion only if it scores at least 1% better on data the champion has "
        "never seen. Where the champion does not beat the naive baseline, the forecast agent serves the naive forecast."
    )


# ------------------------------------------------------------------ tab: EDA
def tab_eda():
    feats = get_table("weather_features")
    if feats is None or feats.empty:
        return empty("No data yet.")
    cols = [c for c in EDA_COLS if c in feats.columns]
    metric = st.selectbox("Metric", cols, format_func=lambda c: LABELS.get(c, c))
    days = st.select_slider("Period", options=[14, 30, 90, 180, 365], value=90)
    df = feats.sort_index()
    df = df[df.index >= df.index.max() - pd.Timedelta(days=days)].copy()
    df.index = local_index(df.index)
    s = df[metric]

    c = st.columns(5)
    c[0].metric("Mean", f"{safe_float(s.mean()):.1f}")
    c[1].metric("Min", f"{safe_float(s.min()):.1f}")
    c[2].metric("Max", f"{safe_float(s.max()):.1f}")
    c[3].metric("Std dev", f"{safe_float(s.std()):.1f}")
    c[4].metric("Missing / filled", f"{100 * df['n_imputed'].gt(0).mean():.1f}%" if "n_imputed" in df else "-")

    f = go.Figure()
    f.add_trace(go.Scatter(x=s.index, y=s, name="hourly", line=dict(color="#b8c2cc", width=1)))
    f.add_trace(
        go.Scatter(
            x=s.index,
            y=s.rolling(24, min_periods=12).mean(),
            name="24 h average",
            line=dict(color=COLORS.get(metric, "#2a6f97"), width=2.4),
        )
    )
    show_fig(layout(f, f"{LABELS.get(metric, metric)} over time", height=340))

    a, b = st.columns(2)
    with a:
        prof = s.groupby(s.index.hour).agg(["mean", lambda x: x.quantile(0.1), lambda x: x.quantile(0.9)])
        prof.columns = ["mean", "p10", "p90"]
        f = go.Figure()
        f.add_trace(go.Scatter(x=prof.index, y=prof["p90"], line=dict(width=0), showlegend=False))
        f.add_trace(
            go.Scatter(
                x=prof.index,
                y=prof["p10"],
                fill="tonexty",
                line=dict(width=0),
                fillcolor="rgba(120,140,160,0.25)",
                name="10-90% range",
            )
        )
        f.add_trace(
            go.Scatter(
                x=prof.index,
                y=prof["mean"],
                name="mean",
                line=dict(color=COLORS.get(metric, "#2a6f97"), width=2.5),
            )
        )
        f.update_xaxes(title="hour of day (Karachi)")
        show_fig(layout(f, "Typical day"))
    with b:
        show_fig(
            layout(
                px.histogram(s.dropna(), nbins=40, color_discrete_sequence=[COLORS.get(metric, "#2a6f97")]),
                "Distribution",
            )
        )

    full = feats.copy()
    full.index = local_index(full.index)
    m = full[metric].groupby(full.index.strftime("%Y-%m")).agg(["mean", "min", "max"]).reset_index()
    m.columns = ["month", "mean", "min", "max"]
    f = go.Figure()
    f.add_trace(go.Bar(x=m["month"], y=m["mean"], name="mean", marker_color=COLORS.get(metric, "#2a6f97")))
    f.add_trace(go.Scatter(x=m["month"], y=m["max"], name="max", mode="markers", marker=dict(color="#555")))
    show_fig(layout(f, "Month by month (all history)"))

    st.markdown("#### How the metrics relate")
    corr = df[cols].corr()
    show_fig(
        layout(
            px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1),
            "Correlation",
            height=460,
        )
    )

    raw = get_table("raw_observations")
    if raw is not None and "aqi_source" in raw.columns:
        st.markdown("#### Where the AQI numbers come from")
        r = raw.copy()
        r.index = local_index(r.index)
        cnt = r.groupby([r.index.strftime("%Y-%m"), "aqi_source"]).size().rename("hours").reset_index()
        cnt.columns = ["month", "source", "hours"]
        show_fig(layout(px.bar(cnt, x="month", y="hours", color="source"), "AQI source per month"))
        st.caption(
            "History comes from Open-Meteo; from the day the hourly job started, AQICN (the Karachi US Consulate "
            "station) is the first choice. A change of source can look like a change in the air."
        )


# ------------------------------------------------------------------ tab: explainability
def tab_explain():
    ex = get_rows("explanations")
    if ex is None or ex.empty:
        return empty("Explanations are created by `python -m src.explain` (also run by the daily training job).")
    ex = ex.sort_values("time")
    ex = ex[ex["run_id"] == ex.iloc[-1]["run_id"]]  # newest run only
    st.caption(f"Generated {to_local(ex['time'].max(), '%d %b %Y, %H:%M')} for the champion models.")
    metrics = sorted(ex["metric"].unique())
    metric = st.selectbox("Metric", metrics, format_func=lambda c: LABELS.get(c, c))
    a, b = st.columns(2)
    with a:
        s = ex[(ex["method"] == "shap") & (ex["metric"] == metric)].sort_values("value").tail(15)
        if len(s):
            show_fig(
                layout(
                    go.Figure(go.Bar(x=s["value"], y=s["feature"], orientation="h", marker_color="#2a6f97")),
                    "SHAP: what the model relies on most",
                    "",
                    480,
                )
            )
            st.caption("Average impact of each feature on the predicted 24 h change, over many recent hours.")
    with b:
        s = ex[(ex["method"] == "lime") & (ex["metric"] == metric)].copy()
        if len(s):
            s = s.reindex(s["value"].abs().sort_values().index).tail(12)
            show_fig(
                layout(
                    go.Figure(
                        go.Bar(
                            x=s["value"],
                            y=s["feature"],
                            orientation="h",
                            marker_color=["#2a9d8f" if safe_float(v, 0.0) > 0 else "#c0392b" for v in s["value"]],
                        )
                    ),
                    "LIME: why the latest forecast looks like this",
                    "",
                    480,
                )
            )
            st.caption("Green pushes the forecast up, red pushes it down, for the newest forecast only.")


# ------------------------------------------------------------------ page
sync_on_reload(force=False)

ui.setup()


def page_home():
    dashboard.home(get_table("forecasts"), get_table("weather_features"), get_state(), get_rows("weather_reports"))


def page_alerts():
    dashboard.alerts(get_state())


def page_reports():
    dashboard.reports(get_rows("weather_reports"))


def page_settings():
    if st.button("Refresh data"):
        st.cache_data.clear()
        sync_on_reload(force=True)
        st.rerun()
    st.caption(st.session_state.get("last_sync_status", ""))
    st.caption(f"Data source: {store.BACKEND}. Data is cached for {TTL // 60} minutes. Times are Karachi time.")


VIEWS = {
    "🏠 Dashboard": page_home,
    "🔔 Alerts": page_alerts,
    "📄 Reports": page_reports,
    "📈 Forecast details": tab_forecast,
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
        st.button(name, key=f"nav-{name}", use_container_width=True, type="primary" if name == view else "secondary",
                  on_click=st.session_state.__setitem__, args=("view", name))
    dashboard.status(get_table("forecasts"))
if view not in list(VIEWS)[:2]:  # Dashboard and Alerts draw their own headers
    st.subheader(view)
safe(VIEWS[view])