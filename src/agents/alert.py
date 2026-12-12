"""Alert Agent: fixed rules over the 24 h forecast of ALL six metrics (+ rain probability).

Rules are plain thresholds (below). The LLM is used ONLY to word the advice for three audiences
(general public / sensitive groups / outdoor workers); if the LLM fails, a template text is used.
Only NEW or ESCALATED alerts trigger wording + the report agent; unchanged alerts are not repeated.
"""
import json
import re

import pandas as pd

from src.agents.common import Ctx, aqi_category, compass, to_local
from src.agents.llm import call_llm

AGENT = "alert"
LEVELS = {"watch": 1, "warning": 2, "danger": 3, "emergency": 4}

# group -> (forecast column, direction, [(threshold, level, label), ...])  highest threshold first
RULES = {
    "air_quality": ("aqi", "ge", [(301, "emergency", "Hazardous air quality"),
                                  (201, "danger", "Very unhealthy air quality"),
                                  (151, "warning", "Unhealthy air quality"),
                                  (101, "watch", "Air unhealthy for sensitive groups")]),
    "heat": ("temperature", "ge", [(40, "danger", "Extreme heat"), (36, "warning", "Heat warning")]),
    "cold": ("temperature", "le", [(10, "watch", "Cold weather")]),
    "rain": ("precipitation", "ge", [(10, "danger", "Heavy rain"), (2.5, "warning", "Rain expected")]),
    "rain_chance": ("rain_probability", "ge", [(60, "watch", "High chance of rain")]),
    "humid": ("humidity", "ge", [(85, "watch", "Very humid")]),
    "dry": ("humidity", "le", [(20, "watch", "Very dry air")]),
    "uv": ("uv_index", "ge", [(11, "danger", "Extreme UV"), (8, "warning", "Very high UV"),
                              (6, "watch", "High UV")]),
    "wind": ("wind_speed", "ge", [(60, "danger", "Damaging winds"), (40, "warning", "Strong winds")]),
}
UNITS = {"aqi": "AQI", "temperature": "°C", "precipitation": "mm/h", "rain_probability": "%",
         "humidity": "%", "uv_index": "UV", "wind_speed": "km/h"}


def evaluate(fc):
    """Apply the rules to the forecast DataFrame -> {group: alert dict}."""
    found = {}
    for group, (col, direction, tiers) in RULES.items():
        s = fc[col]
        for thr, level, label in tiers:
            hit = s[s >= thr] if direction == "ge" else s[s <= thr]
            if hit.empty:
                continue
            peak_t = s.idxmax() if direction == "ge" else s.idxmin()
            # the window = the continuous run of hours (gaps <= 1 h) around the peak, not the whole 24 h
            run_start = run_end = peak_t
            step = pd.Timedelta(hours=1)
            while (run_start - step) in hit.index:
                run_start -= step
            while (run_end + step) in hit.index:
                run_end += step
            found[group] = {"group": group, "level": level, "label": label, "metric": col,
                            "threshold": thr, "peak": round(float(s[peak_t]), 1),
                            "peak_time": peak_t.isoformat(),
                            "first": run_start.isoformat(), "last": run_end.isoformat()}
            break   # highest tier first -> highest severity only
    return found


def _fallback_text(a):
    when = f"{to_local(a['first'], '%H:%M')}-{to_local(a['last'], '%H:%M')}"
    u = UNITS[a["metric"]]
    base = f"{a['label']} expected around {when} (peak {a['peak']} {u})."
    adv = {
        "air_quality": ("Limit long outdoor activity.", "Stay indoors, keep medicines at hand, use masks outside.",
                        "Wear an N95 mask and take breaks in clean indoor air."),
        "heat": ("Drink water, avoid midday sun.", "Elderly, children and heart patients should stay in cool places.",
                 "Work in shifts, rest in shade every hour, drink water often."),
        "cold": ("Dress warmly.", "Keep elderly and infants warm.", "Wear layers when working outdoors."),
        "rain": ("Carry an umbrella, expect slow traffic.", "Avoid flooded roads and walking in water.",
                 "Secure equipment, avoid electrical work in the wet."),
        "rain_chance": ("Keep an umbrella ready.", "Plan trips with rain in mind.", "Plan outdoor tasks for dry hours."),
        "humid": ("Stay hydrated.", "Avoid heavy activity.", "Take extra rest breaks."),
        "dry": ("Drink water, use moisturiser.", "Asthma patients should watch symptoms.", "Drink water regularly."),
        "uv": ("Use sunscreen and sunglasses.", "Keep children and light-skinned people out of midday sun.",
               "Cover up, use sunscreen, work in shade at midday."),
        "wind": ("Secure loose objects.", "Avoid exposed areas.", "Do not work at height or near unsecured loads."),
    }[a["group"]]
    return {"public": f"{base} {adv[0]}", "sensitive_groups": f"{base} {adv[1]}",
            "outdoor_workers": f"{base} {adv[2]}"}


def _llm_texts(new, ctx):
    items = [{"group": a["group"], "level": a["level"], "what": a["label"],
              "peak": f"{a['peak']} {UNITS[a['metric']]}",
              "from": to_local(a["first"], "%H:%M"), "until": to_local(a["last"], "%H:%M")} for a in new]
    prompt = ("You write short public weather/air-quality alerts for Karachi, Pakistan. For EACH alert below write "
              "one or two plain sentences of advice for three audiences: public, sensitive_groups (children, elderly, "
              "asthma/heart patients, pregnant women) and outdoor_workers. Use only the facts given, do not invent "
              "numbers. Answer with ONLY a JSON object: {\"<group>\": {\"public\": \"..\", \"sensitive_groups\": \"..\", "
              "\"outdoor_workers\": \"..\"}, ...}\n\nAlerts:\n" + json.dumps(items))
    text = call_llm(AGENT, prompt, ctx.log, max_tokens=2000)
    if not text:
        return {}
    m = re.search(r"\{.*\}", text, re.S)
    try:
        data = json.loads(m.group(0)) if m else {}
    except Exception:
        ctx.log.add("failure_log", agent=AGENT, model="", error="LLM answer was not valid JSON",
                    prompt=prompt[:500], latency_ms=0)
        return {}
    ok = {}
    for g, v in data.items():
        if isinstance(v, dict) and all(isinstance(v.get(k), str) and v[k].strip()
                                       for k in ("public", "sensitive_groups", "outdoor_workers")):
            ok[g] = {k: v[k].strip() for k in ("public", "sensitive_groups", "outdoor_workers")}
    return ok


def run(ctx: Ctx):
    log = ctx.log
    fc = ctx.cache.get("forecast")
    if fc is None:
        log.decision(AGENT, "skipped", "no forecast available this run")
        ctx.cache["new_alerts"] = []
        return {"ok": False}

    found = evaluate(fc)
    active = ctx.state.get("active_alerts", {})
    new, unchanged, cleared = [], [], []

    for g, a in found.items():
        prev = active.get(g)
        if prev is None or LEVELS[a["level"]] > LEVELS[prev["level"]]:
            new.append(a)
        else:
            unchanged.append(a)
    for g, prev in active.items():
        if g not in found:
            cleared.append(prev)

    texts = _llm_texts(new, ctx) if new else {}
    source = {}
    for a in new:
        if a["group"] in texts:
            a["texts"], source[a["group"]] = texts[a["group"]], "llm"
        else:
            a["texts"], source[a["group"]] = _fallback_text(a), "template"
        for aud, txt in a["texts"].items():
            log.add("alerts", event="new", alert_group=a["group"], level=a["level"], label=a["label"],
                    metric=a["metric"], peak=a["peak"], threshold=a["threshold"],
                    window_start=a["first"], window_end=a["last"], audience=aud, text=txt,
                    generated_by=source[a["group"]])
        log.decision(AGENT, "new_alert", f"{a['group']} {a['level']}: {a['label']} peak {a['peak']} "
                                         f"({source[a['group']]} wording)")
    for a in unchanged:
        a["texts"] = active[a["group"]].get("texts", _fallback_text(a))
    for p in cleared:
        log.add("alerts", event="cleared", alert_group=p["group"], level=p["level"], label=p["label"],
                metric=p["metric"], peak=p["peak"], threshold=p["threshold"], window_start=p["first"],
                window_end=p["last"], audience="all", text="Alert cleared", generated_by="rule")
        log.decision(AGENT, "alert_cleared", f"{p['group']}: {p['label']}")
    if not new and not cleared:
        log.decision(AGENT, "no_change",
                     f"{len(unchanged)} active alert(s) unchanged" if unchanged else "no alert conditions")

    ctx.state["active_alerts"] = {a["group"]: a for a in new + unchanged}
    ctx.cache["new_alerts"] = new
    ctx.cache["active_alerts"] = new + unchanged
    return {"ok": True, "new": len(new), "cleared": len(cleared)}