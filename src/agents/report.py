"""Weather Report Agent: news-style report for Karachi.

Runs (a) once per local day (first run after 05:00 Karachi time) and (b) right after a NEW alert.
The LLM only writes the prose from a facts JSON; its output is rejected if it does not contain the
real peak temperature, and then a template report is saved instead.
"""
import json

from src import config
from src.agents.common import Ctx, aqi_category, circular_mean, compass, to_local, uv_category
from src.agents.llm import call_llm

AGENT = "report"


def _facts(fc, alerts):
    hi_t = fc["temperature"].idxmax()
    lo_t = fc["temperature"].idxmin()
    aqi_t = fc["aqi"].idxmax()
    uv_t = fc["uv_index"].idxmax()
    wd = circular_mean(fc["wind_direction"])
    return {
        "city": config.CITY,
        "period": f"{to_local(fc.index[0], '%a %d %b %H:%M')} to {to_local(fc.index[-1], '%a %d %b %H:%M')} (Karachi time)",
        "temperature_high_c": round(float(fc.loc[hi_t, "temperature"])), "temperature_high_at": to_local(hi_t, "%H:%M"),
        "temperature_low_c": round(float(fc.loc[lo_t, "temperature"])), "temperature_low_at": to_local(lo_t, "%H:%M"),
        "humidity_range_pct": [round(float(fc["humidity"].min())), round(float(fc["humidity"].max()))],
        "aqi_peak": round(float(fc.loc[aqi_t, "aqi"])), "aqi_peak_at": to_local(aqi_t, "%H:%M"),
        "aqi_category_at_peak": aqi_category(fc.loc[aqi_t, "aqi"]),
        "uv_peak": round(float(fc.loc[uv_t, "uv_index"]), 1), "uv_category_at_peak": uv_category(fc.loc[uv_t, "uv_index"]),
        "wind_avg_kmh": round(float(fc["wind_speed"].mean())), "wind_max_kmh": round(float(fc["wind_speed"].max())),
        "wind_from": compass(wd),
        "rain_total_mm": round(float(fc["precipitation"].sum()), 1),
        "rain_probability_max_pct": round(float(fc["rain_probability"].max())),
        "alerts": [f"{a['label']} (peak {a['peak']}, {to_local(a['first'], '%H:%M')}-{to_local(a['last'], '%H:%M')})"
                   for a in alerts],
    }


def _template(f):
    head = f"Karachi today: highs near {f['temperature_high_c']}°C, air quality {f['aqi_category_at_peak'].lower()}"
    paras = [
        f"Temperatures in Karachi will climb to {f['temperature_high_c']}°C around {f['temperature_high_at']} and "
        f"drop to {f['temperature_low_c']}°C near {f['temperature_low_at']} during the next 24 hours, with humidity "
        f"between {f['humidity_range_pct'][0]}% and {f['humidity_range_pct'][1]}%.",
        f"Air quality is forecast to peak at an AQI of {f['aqi_peak']} ({f['aqi_category_at_peak']}) around "
        f"{f['aqi_peak_at']}. The UV index reaches {f['uv_peak']} ({f['uv_category_at_peak']}) at midday.",
        f"Winds from the {f['wind_from']} will average {f['wind_avg_kmh']} km/h, with speeds up to "
        f"{f['wind_max_kmh']} km/h. Expected rainfall is {f['rain_total_mm']} mm, with a maximum rain probability of "
        f"{f['rain_probability_max_pct']}%.",
    ]
    if f["alerts"]:
        paras.append("Active alerts: " + "; ".join(f["alerts"]) + ".")
    return head, "\n\n".join(paras)


def _valid(text, f):
    return str(f["temperature_high_c"]) in text and len(text) > 200


def run(ctx: Ctx):
    log = ctx.log
    fc = ctx.cache.get("forecast")
    if fc is None:
        log.decision(AGENT, "skipped", "no forecast available this run")
        return {"ok": False}

    local = ctx.now.tz_localize("UTC").tz_convert("Asia/Karachi")
    today = local.strftime("%Y-%m-%d")
    new_alerts = ctx.cache.get("new_alerts", [])
    if new_alerts:
        trigger = "new_alert"
    elif ctx.state.get("last_report_date") != today and local.hour >= 5:
        trigger = "daily"
    else:
        log.decision(AGENT, "skipped", f"daily report for {today} already written and no new alert")
        return {"ok": True, "written": False}

    facts = _facts(fc, ctx.cache.get("active_alerts", []))
    prompt = ("You are a news weather reporter. Write a short news-style weather report for the next 24 hours in "
              f"{config.CITY}, Pakistan using ONLY the facts in this JSON (do not invent numbers, say the times as "
              "given). First line: a headline (max 12 words, no quotes, no markdown). Then 3-4 short paragraphs: "
              "weather, air quality, UV and wind/rain, and what people should do. If alerts exist, mention them "
              "prominently. Plain text only.\n\nFacts:\n" + json.dumps(facts))
    text = call_llm(AGENT, prompt, log, max_tokens=2000)

    by = "llm"
    if text and _valid(text, facts):
        lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
        headline = lines[0].lstrip("# *").strip()
        body = "\n\n".join(lines[1:])
        if not body:
            by = "template"
    else:
        by = "template"
        if text:
            log.add("failure_log", agent=AGENT, model="", error="LLM report rejected (missing facts / too short)",
                    prompt=prompt[:500], latency_ms=0)
    if by == "template":
        headline, body = _template(facts)

    log.add("weather_reports", headline=headline, body=body, generated_by=by, trigger_type=trigger,
            facts=json.dumps(facts), for_date=today)
    ctx.state["last_report_date"] = today
    log.decision(AGENT, "report_written", f"trigger={trigger}, generated_by={by}: {headline}")
    return {"ok": True, "written": True, "generated_by": by}