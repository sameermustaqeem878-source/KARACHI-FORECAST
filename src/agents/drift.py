"""Drift Agent: watches for two kinds of drift and reacts.

DATA drift  : live feature distribution (last 7 days) vs the training data just before it (the 30 days
              before those 7 days). PSI per feature (threshold 0.25); drift if >= 3 features exceed it.
              (A whole-year reference would flag every season change as drift, so a recent reference is used.)
MODEL drift : rolling 72 h MAE of the forecasts in the Forecast Ledger vs what really happened, divided by the
              champion's validation MAE. Ratio > 1.5 on >= 2 metrics = model drift.

On drift: team alert (alerts table + optional TEAM_WEBHOOK_URL), drift_log rows, and an extra training run is
triggered through the GitHub Actions API (workflow train_on_drift.yml). 24 h cooldown between triggers.
"""
import os

import numpy as np
import pandas as pd

from src import registry, store
from src.agents.common import Ctx

AGENT = "drift"
DATA_FEATURES = ["aqi", "temperature", "humidity", "wind_speed", "pressure", "uv_index", "pm2_5"]
PSI_THRESHOLD = 0.25
MIN_FEATURES_DRIFTED = 3
REF_DAYS, LIVE_DAYS = 30, 7
MODEL_MAE_RATIO = 1.5
MODEL_MIN_METRICS = 2
MODEL_WINDOW_H, MODEL_MIN_POINTS = 72, 24
COOLDOWN_H = 24
MODEL_METRICS = ["aqi", "temperature", "humidity", "wind_speed", "precipitation", "uv_index"]


def psi(ref, live, bins=10):
    ref, live = np.asarray(ref, float), np.asarray(live, float)
    ref, live = ref[~np.isnan(ref)], live[~np.isnan(live)]
    if len(ref) < 50 or len(live) < 24:
        return np.nan
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    l = np.histogram(live, edges)[0] / len(live)
    r, l = np.clip(r, 1e-4, None), np.clip(l, 1e-4, None)
    return float(np.sum((l - r) * np.log(l / r)))


def ks_stat(ref, live):
    ref, live = np.sort(np.asarray(ref, float)), np.sort(np.asarray(live, float))
    ref, live = ref[~np.isnan(ref)], live[~np.isnan(live)]
    if len(ref) == 0 or len(live) == 0:
        return np.nan
    allv = np.concatenate([ref, live])
    return float(np.max(np.abs(np.searchsorted(ref, allv, side="right") / len(ref)
                               - np.searchsorted(live, allv, side="right") / len(live))))


def data_drift(all_df, champs=None):
    live = all_df.iloc[-LIVE_DAYS * 24:]
    ref = all_df.loc[live.index[0] - pd.Timedelta(days=REF_DAYS): live.index[0] - pd.Timedelta(hours=1)]
    out = {}
    for f in DATA_FEATURES:
        if f in all_df.columns:
            out[f] = {"psi": psi(ref[f], live[f]), "ks": ks_stat(ref[f], live[f])}
    return out


def model_drift(ctx, champs):
    led = store.read_rows("forecast_ledger")
    all_df = ctx.all_df()
    if led is None or "kind" not in led.columns or all_df is None:
        return {}
    led = led[led["kind"] == "forecast"].copy()
    if led.empty:
        return {}
    led["target_time"] = pd.to_datetime(led["target_time"])
    out = {}
    for m in MODEL_METRICS:
        champ = champs.get(m)
        if champ is None or not champ.get("beats_naive", True) or not champ.get("mae"):
            continue    # metrics served by the naive fallback have no model to drift
        d = led[led["metric"] == m].drop_duplicates("target_time", keep="last")
        d = d[d["target_time"].isin(all_df.index)].sort_values("target_time").tail(MODEL_WINDOW_H)
        if len(d) < MODEL_MIN_POINTS:
            continue
        actual = all_df.loc[d["target_time"], m].values
        mae = float(np.nanmean(np.abs(d["forecast"].values - actual)))
        out[m] = {"recent_mae": mae, "validation_mae": float(champ["mae"]),
                  "ratio": mae / max(float(champ["mae"]), 1e-9), "n": int(len(d))}
    return out


def _trigger_training(reason, log):
    repo, token = os.getenv("GITHUB_REPOSITORY"), os.getenv("GH_DISPATCH_TOKEN")
    if not repo or not token:
        return "training_trigger_not_configured (set GITHUB_REPOSITORY and GH_DISPATCH_TOKEN)"
    import requests
    try:
        r = requests.post(f"https://api.github.com/repos/{repo}/actions/workflows/train_on_drift.yml/dispatches",
                          headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
                          json={"ref": os.getenv("GITHUB_REF_NAME", "main"), "inputs": {"reason": reason[:200]}},
                          timeout=20)
        if r.status_code == 204:
            return "training_triggered"
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
    except Exception as e:
        log.add("failure_log", agent=AGENT, model="", error=f"training trigger failed: {e}", prompt="", latency_ms=0)
        return f"training_trigger_failed ({type(e).__name__})"


def _notify_team(msg, log):
    url = os.getenv("TEAM_WEBHOOK_URL")
    if not url:
        return "dashboard_only"
    import requests
    try:
        requests.post(url, json={"text": msg, "content": msg}, timeout=15).raise_for_status()
        return "webhook_sent"
    except Exception as e:
        log.add("failure_log", agent=AGENT, model="", error=f"team webhook failed: {e}", prompt="", latency_ms=0)
        return "webhook_failed"


def run(ctx: Ctx):
    log = ctx.log
    all_df = ctx.all_df()
    champs = {k: v for k, v in registry.load_champions().items()}
    if all_df is None or len(all_df) < 24 * 7:
        log.decision(AGENT, "skipped", "not enough history for drift checks")
        return {"ok": False}

    dd = data_drift(all_df, champs)
    md = model_drift(ctx, champs)
    drifted_feats = [f for f, v in dd.items() if v["psi"] == v["psi"] and v["psi"] > PSI_THRESHOLD]
    drifted_models = [m for m, v in md.items() if v["ratio"] > MODEL_MAE_RATIO]
    data_flag = len(drifted_feats) >= MIN_FEATURES_DRIFTED
    model_flag = len(drifted_models) >= MODEL_MIN_METRICS

    ctx.state["drift_metrics"] = {
        "checked_at": ctx.now.isoformat(),
        "data": {f: {k: (None if v[k] != v[k] else round(v[k], 4)) for k in v} for f, v in dd.items()},
        "model": {m: {k: round(v[k], 4) if isinstance(v[k], float) else v[k] for k in v} for m, v in md.items()},
        "data_drift": data_flag, "model_drift": model_flag}

    last = ctx.state.get("last_drift_trigger")
    cooling = bool(last) and (ctx.now - pd.Timestamp(last)) < pd.Timedelta(hours=COOLDOWN_H)

    if not (data_flag or model_flag):
        action = "none"
        log.decision(AGENT, "no_drift", f"data: {len(drifted_feats)}/{len(dd)} features over PSI {PSI_THRESHOLD}; "
                                        f"model: {len(drifted_models)}/{len(md)} metrics over {MODEL_MAE_RATIO}x MAE")
    else:
        reasons = []
        if data_flag:
            reasons.append("data drift in " + ", ".join(drifted_feats))
        if model_flag:
            reasons.append("model drift in " + ", ".join(drifted_models))
        reason = "; ".join(reasons)
        if cooling:
            action = f"cooldown (training already triggered at {last})"
        else:
            msg = f"[Karachi forecast] Drift detected: {reason}. Extra training requested."
            notified = _notify_team(msg, log)
            action = f"team_alerted:{notified}; {_trigger_training(reason, log)}"
            ctx.state["last_drift_trigger"] = ctx.now.isoformat()
            log.add("alerts", event="drift", alert_group="drift", level="warning", label="Drift detected",
                    metric="", peak=0, threshold=0, window_start=ctx.now.isoformat(),
                    window_end=ctx.now.isoformat(), audience="team", text=msg, generated_by="rule")
        log.decision(AGENT, "drift_detected", f"{reason} -> {action}")
        if data_flag:
            for f in drifted_feats:
                log.add("drift_log", metric=f, drift_type="data", score=round(dd[f]["psi"], 4),
                        threshold=PSI_THRESHOLD, action=action)
        if model_flag:
            for m in drifted_models:
                log.add("drift_log", metric=m, drift_type="model", score=round(md[m]["ratio"], 4),
                        threshold=MODEL_MAE_RATIO, action=action)
    return {"ok": True, "data_drift": data_flag, "model_drift": model_flag}