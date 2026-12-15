"""Forecast Agent: runs every hour right after the feature pipeline.

For the newest 24 feature rows (no target yet) the champion model of every metric predicts the value
24 h ahead, which gives the forecast for latest+1h ... latest+24h. The result is saved to the
`forecasts` table (Feature Store) and to the Forecast Ledger.

Fallback rule: a metric uses the NAIVE forecast (current value) when it has no champion, when its
champion does not beat the naive baseline (beats_naive == False), or when the model call fails.
"""
import json

import numpy as np
import pandas as pd

from src import registry, store
from src.agents.common import FORECAST_METRICS, NUMERIC_TARGETS, Ctx
from src.features import TARGET_COLS
from src.models import classical

AGENT = "forecast"
MAX_DATA_AGE_H = 3
MAX_FILL_H = 6              # forecast hours with no model/naive value (data gap) are interpolated up to this many hours
CLIP = {"aqi": (0, 500), "humidity": (0, 100), "rain_probability": (0, 100)}


def _predict_metric(champ, metric, all_df, rows):
    bundle = registry.load_bundle(champ["version"], champ["file"])
    fam = champ["family"]
    if fam == "sarimax":
        from src.models import sarimax
        s = sarimax.forecast_next24(bundle, all_df)
        return pd.Series(np.asarray(s), index=rows + pd.Timedelta(hours=24))
    if fam == "lstm":
        from src.models import lstm
        p = lstm.predict_bundle(bundle, all_df, rows)[metric]
    else:
        p = classical.predict_bundle(bundle, all_df, rows)[metric]
    p.index = p.index + pd.Timedelta(hours=24)
    return p


def run(ctx: Ctx):
    log = ctx.log
    all_df = ctx.all_df()
    if all_df is None or all_df.empty:
        log.decision(AGENT, "skipped", "no feature data yet - run the feature pipeline first")
        return {"ok": False}

    # a few missing hours in the newest rows (API downtime) must not kill the forecast: carry the last value forward
    all_df = all_df.copy()
    all_df[TARGET_COLS] = all_df[TARGET_COLS].ffill(limit=6)
    rows = all_df.index[-24:]
    latest = rows[-1]
    age_h = (ctx.now - latest) / pd.Timedelta(hours=1)
    if age_h > MAX_DATA_AGE_H:
        log.decision(AGENT, "stale_data", f"newest feature row is {age_h:.0f} h old - forecast is based on old data")
        log.add("failure_log", agent=AGENT, model="", error=f"stale data: newest row {age_h:.0f} h old",
                prompt="", latency_ms=0)

    champs = registry.load_champions()
    target_times = rows + pd.Timedelta(hours=24)
    out = pd.DataFrame(index=target_times)
    used = {}

    for t in TARGET_COLS:
        champ = champs.get(t)
        naive = pd.Series(all_df.loc[rows, t].values, index=target_times)
        series, family = naive, "naive"
        if champ is None:
            log.decision(AGENT, "naive_fallback", f"{t}: no champion model")
        elif not champ.get("beats_naive", True):
            log.decision(AGENT, "naive_fallback", f"{t}: champion {champ['family']} does not beat the naive baseline")
        else:
            try:
                p = _predict_metric(champ, t, all_df, rows)
                bad = p.isna()
                if bad.all():
                    feat_nan = all_df.loc[rows, [c for c in all_df.columns if not c.startswith("target_")]].isna().mean().mean()
                    raise ValueError(f"model returned NaN for all 24 hours (current value missing in "
                                     f"{int(all_df.loc[rows, t].isna().sum())} of 24 rows, {feat_nan:.0%} of all features missing)")
                if bad.any():       # only some hours: those hours use the naive value
                    log.decision(AGENT, "partial_naive", f"{t}: {int(bad.sum())} of 24 hours had no model output -> naive for those")
                    p = p.fillna(naive)
                series, family = p, champ["family"]
            except Exception as e:
                msg = f"{type(e).__name__}: {e}"
                log.decision(AGENT, "model_failed", f"{t}: {msg} -> naive fallback")
                log.add("failure_log", agent=AGENT, model=champ["family"], error=f"{t}: {msg}",
                        prompt="", latency_ms=0)
        out[t] = series.reindex(target_times).fillna(naive).values
        used[t] = {"family": family, "version": champ["version"] if champ and family != "naive" else None}

    # hours whose input rows are missing (API downtime) come out empty: join them to their neighbours so the
    # forecast is a continuous 24-hour line (wind uses sin/cos, so it can be interpolated safely below)
    gap_hours = int(out.isna().any(axis=1).sum())
    if gap_hours:
        log.decision(AGENT, "gaps_filled", f"{gap_hours} of 24 forecast hours had no value (missing input data) "
                     f"-> interpolated (max {MAX_FILL_H} h in a row)")
        out = out.interpolate(method="time", limit=MAX_FILL_H, limit_direction="both")

    # wind direction from the predicted sin/cos
    out["wind_direction"] = np.rad2deg(np.arctan2(out["wind_sin"], out["wind_cos"])) % 360

    # rain probability
    rain = champs.get("rain")
    try:
        if rain is None:
            raise ValueError("no rain champion")
        rb = registry.load_bundle(rain["version"], rain["file"])
        pr = pd.Series(classical.predict_rain(rb, all_df, rows).values, index=out.index)
        out["rain_probability"] = pr.interpolate(method="time", limit=MAX_FILL_H, limit_direction="both") * 100
        used["rain_probability"] = {"family": rb["family"], "version": rain["version"]}
    except Exception as e:
        out["rain_probability"] = (out["precipitation"] >= 0.1).astype(float) * 100
        used["rain_probability"] = {"family": "rule(precip>=0.1mm)", "version": None}
        log.decision(AGENT, "model_failed", f"rain_probability: {e} -> rule fallback")
        log.add("failure_log", agent=AGENT, model="rain_rf", error=f"rain_probability: {e}",
                prompt="", latency_ms=0)

    for c, (lo, hi) in CLIP.items():
        out[c] = out[c].clip(lo, hi)
    for c in ["precipitation", "uv_index", "wind_speed"]:
        out[c] = out[c].clip(lower=0)
    out = out[FORECAST_METRICS].round(2)

    meta = {"issued_at": ctx.now.isoformat(), "data_until": latest.isoformat(), "run_id": ctx.run_id,
            "models": json.dumps({k: v["family"] for k, v in used.items()})}
    save = out.copy()
    for k, v in meta.items():
        save[k] = v
    store.upsert("forecasts", save)

    # Forecast Ledger: the 24 h-ahead forecast made now (time, metric, forecast)
    last_target = target_times[-1]
    used["wind_direction"] = used["wind_sin"]
    for m in FORECAST_METRICS:
        log.add("forecast_ledger", kind="forecast", time=ctx.now, metric=m,
                target_time=last_target.isoformat(), forecast=float(out.loc[last_target, m]),
                model_family=used[m]["family"], model_version=used[m]["version"])

    ctx.cache["forecast"] = out
    ctx.cache["forecast_used"] = used
    log.decision(AGENT, "forecast_saved",
                 f"{len(out)} hours {target_times[0]} -> {target_times[-1]} | "
                 + ", ".join(f"{m}:{used[m]['family']}" for m in NUMERIC_TARGETS[:6]))
    ctx.state["last_forecast_run"] = ctx.now.isoformat()
    return {"ok": True, "rows": len(out)}