"""Look of the dashboard: styles, the hero with its 24-hour air strip, and chart styling."""
import base64
import html
from pathlib import Path

import streamlit as st

# US AQI bands: upper limit, name, background, text colour, advice
BANDS = [
    (50, "Good", "#5fbf8f", "#0c2c1d", "A good day to be outdoors."),
    (100, "Moderate", "#f2cf5b", "#3a2c00", "Fine for most people. Sensitive people should take it easy."),
    (150, "Unhealthy for sensitive groups", "#f09a4a", "#3b1c00", "Children, elders and asthma patients should limit time outside."),
    (200, "Unhealthy", "#d9534a", "#ffffff", "Wear a mask outside and keep heavy exercise indoors."),
    (300, "Very unhealthy", "#8e5ea2", "#ffffff", "Stay indoors where you can and close the windows."),
    (10_000, "Hazardous", "#7a2e3a", "#ffffff", "Avoid going outside."),
]

CSS = """<style>
.stApp {background:radial-gradient(circle at 70% 0,#16244a,#0b1224 55%)}
[data-testid="stSidebar"] {background:#0f1830}
.block-container {max-width:1300px;padding-top:3.5rem}
.card,.hero,[data-testid="stMetric"],[data-testid="stPlotlyChart"] {background:#131d36;border:1px solid #26355c;border-radius:18px;padding:14px}
.card,.hero {margin-bottom:14px}
.card small,.hero .sub {color:#a9b6d8}
.grid {display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:12px;margin-bottom:14px}
.grid .card {margin:0;border-top:3px solid var(--c)}
.grid b {display:block;font-size:30px;line-height:1.3;color:#fff}
.now {background:linear-gradient(160deg,#2b3a78,#7a4f80 65%,#c97b5a);border-radius:18px;padding:20px;margin-bottom:14px;color:#fff}
.now b {display:block;font-size:72px;line-height:1.1}
.hero .big {font-size:30px;font-weight:800;color:#fff}
.hero .dot {display:inline-block;width:.6em;height:.6em;border-radius:50%;margin-right:.3em}
.strip {display:flex;gap:3px;overflow-x:auto;margin:12px 0 6px}
.hr {flex:1 0 40px;text-align:center;border-radius:20px;padding:10px 0;font-size:12px}
.hr b {display:block;font-size:16px}
[data-testid="stSidebar"] div[role="radiogroup"] > label {width:100%;padding:9px 12px;border-radius:10px;margin:0}
[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {display:none}
[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {background:#1d4f9e}
[data-testid="stSidebar"] div[role="radiogroup"] > label:focus-within {outline:2px solid #4d9fff}
@media (min-width:768px) {
  [data-testid="stSidebarCollapseButton"], [data-testid="stSidebarResizeHandle"] {display:none !important}
}
/* no inner scrollbars on graphs; the sidebar still scrolls, its bar is just hidden */
[data-testid="stPlotlyChart"] {padding:0;overflow:hidden !important}
[data-testid="stPlotlyChart"] * {scrollbar-width:none}
[data-testid="stPlotlyChart"] *::-webkit-scrollbar, [data-testid="stPlotlyChart"]::-webkit-scrollbar {display:none}
[data-testid="stSidebar"], [data-testid="stSidebar"] * {scrollbar-width:none}
[data-testid="stSidebar"] ::-webkit-scrollbar {display:none}
</style>"""


# Mazar-e-Quaid at night, drawn as a silhouette. A photo saved as app/assets/mazar.jpg replaces it.
SKYLINE = """<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 300 190'>
<g fill='#1b2a52'><path d='M0 150V128h18v-14h14v22h16v-10h20v24zM232 150v-30h14v10h18v-22h16v18h20v24z'/></g>
<g fill='#8793b8'>
<path d='M104 80C104 50 128 38 147 30L150 16L153 30C172 38 196 50 196 80Z'/>
<rect x='100' y='79' width='100' height='8'/>
<path d='M90 87H210L220 152H80Z'/>
<rect x='62' y='152' width='176' height='9'/><rect x='44' y='161' width='212' height='9'/>
</g>
<path fill='#1b2a52' d='M135 152V120Q137 105 150 98Q163 105 165 120V152Z'/>
<g fill='#0a1020'><circle cx='30' cy='166' r='16'/><circle cx='56' cy='173' r='12'/><circle cx='250' cy='172' r='13'/>
<circle cx='276' cy='165' r='17'/><rect y='170' width='300' height='20'/></g></svg>"""


def _backdrop():
    photo = Path(__file__).parent / "assets" / "mazar.jpg"
    mime, data = ("image/jpeg", photo.read_bytes()) if photo.exists() else ("image/svg+xml", SKYLINE.encode())
    url = f"data:{mime};base64,{base64.b64encode(data).decode()}"
    return ('<style>[data-testid="stSidebar"] {--sbtint1:rgba(10,16,36,.45);--sbtint2:rgba(10,16,36,.05);--sbbase:#0f1830;'
            f'--sbimg:url("{url}");'
            'background:linear-gradient(var(--sbtint1),var(--sbtint2)),var(--sbimg) bottom center/cover no-repeat,var(--sbbase)}'
            '[data-testid="stSidebarUserContent"] {padding-bottom:190px}'
            '[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap:.4rem}'
            '[data-testid="stSidebar"] button {min-height:34px;padding-top:2px;padding-bottom:2px}'
            '[data-testid="stSidebar"] button[kind="secondary"] {background:transparent;border-color:transparent;box-shadow:none}'
            '[data-testid="stSidebar"] button[kind="secondary"]:hover {background:rgba(77,159,255,.15)}'
            '[data-testid="stSidebar"] button[kind="primary"] {background:#1d4f9e;border-color:#1d4f9e}'
            '[data-testid="stSidebar"] button, [data-testid="stSidebar"] button > div {justify-content:flex-start;text-align:left}'
            '</style>')


# ---------------------------------------------------------------- colour themes (chosen on the Settings page)
THEMES = {
    "Midnight Blue": dict(bg1="#16244a", bg2="#0b1224", card="#131d36", deep="#0d1730", head="#16244a", line="#26355c", accent="#1d4f9e"),
    "Deep Ocean": dict(bg1="#0f4452", bg2="#051a20", card="#0d2b34", deep="#0a2229", head="#123c48", line="#1f5160", accent="#12899b"),
    "Royal Violet": dict(bg1="#2e2068", bg2="#0f0a24", card="#1b1442", deep="#150f35", head="#271c5c", line="#3d3180", accent="#6d4ae0"),
    "Emerald Night": dict(bg1="#0f4533", bg2="#06160f", card="#0d2a1f", deep="#0a2018", head="#123d2d", line="#1f5640", accent="#1f9d63"),
    "Warm Dusk": dict(bg1="#52203f", bg2="#190a16", card="#2a1224", deep="#210e1c", head="#3a1a30", line="#5d2c4f", accent="#c04a7a"),
    "Graphite": dict(bg1="#262b38", bg2="#0b0c10", card="#171a21", deep="#12141a", head="#202531", line="#2e3441", accent="#3b6fd8"),
}
DEFAULT_THEME = "Midnight Blue"


def current_theme():
    name = st.session_state.get("theme") or st.query_params.get("theme") or DEFAULT_THEME
    return name if name in THEMES else DEFAULT_THEME


def set_theme(name):
    st.session_state["theme"] = name
    st.query_params["theme"] = name      # keeps the choice when the page is refreshed


def _rgb(hex_colour):
    h = hex_colour.lstrip("#")
    return ", ".join(str(int(h[i:i + 2], 16)) for i in (0, 2, 4))


def theme_css():
    t = THEMES[current_theme()]
    return f"""<style>
.stApp{{background:radial-gradient(circle at 70% 0,{t['bg1']},{t['bg2']} 55%) !important}}
[data-testid="stHeader"]{{background:{t['bg2']} !important}}
[data-testid="stSidebar"]{{--sbtint1:rgba({_rgb(t['bg2'])},.5);--sbtint2:rgba({_rgb(t['bg2'])},.08);--sbbase:{t['bg2']}}}
.card,.hero,[data-testid="stMetric"],[data-testid="stPlotlyChart"],.rcard2,.rp-row,.lgwrap,.abox{{background:{t['card']} !important;border-color:{t['line']} !important}}
.atile,.atodo{{background:{t['deep']} !important;border-color:{t['line']} !important}}
.lg th{{background:{t['head']} !important}}
.st-key-featured{{border-color:{t['line']} !important}}
button[kind="primary"]{{background:{t['accent']} !important;border-color:{t['accent']} !important}}
</style>"""


def theme_picker():
    """Swatches for every theme; clicking a name switches the whole dashboard."""
    current = current_theme()
    names = list(THEMES)
    for row in range(0, len(names), 3):
        for col, name in zip(st.columns(3), names[row:row + 3]):
            t = THEMES[name]
            on = name == current
            col.markdown(
                f'<div style="height:64px;border-radius:14px;background:radial-gradient(circle at 70% 0,{t["bg1"]},{t["bg2"]} 75%);'
                f'border:2px solid {t["accent"] if on else t["line"]};box-shadow:{"0 0 14px " + t["accent"] if on else "none"};'
                f'display:flex;align-items:flex-end;padding:8px"><span style="width:26px;height:10px;border-radius:5px;'
                f'background:{t["accent"]}"></span><span style="width:18px;height:10px;border-radius:5px;margin-left:6px;'
                f'background:{t["card"]}"></span></div>', unsafe_allow_html=True)
            col.button(("✓ " if on else "") + name, key=f"theme-{name}", width="stretch",
                       type="primary" if on else "secondary", on_click=set_theme, args=(name,))


def band(aqi):
    return next(b for b in BANDS if aqi <= b[0])


def setup():
    st.markdown(CSS + _backdrop() + theme_css(), unsafe_allow_html=True)


def hero(fc, to_local):
    """Headline verdict for the worst hour, then one pill per forecast hour coloured by AQI."""
    rows = fc.dropna(subset=["aqi"])
    if rows.empty:
        return
    peak_time = rows["aqi"].idxmax()
    peak = float(rows["aqi"].max())
    _, name, colour, _, advice = band(peak)
    pills = []
    for time, r in rows.iterrows():
        _, label, bg, ink, _ = band(float(r["aqi"]))
        temp = "" if r["temperature"] != r["temperature"] else f"{r['temperature']:.0f}°"
        hour = html.escape(to_local(time, "%H"))
        pills.append(f'<div class="hr" style="background:{bg};color:{ink}" title="{hour}:00, {label}">'
                     f'{hour}<b>{r["aqi"]:.0f}</b>{temp}</div>')
    st.markdown(
        f'<div class="hero"><div class="sub">Karachi air, next 24 hours</div>'
        f'<div class="big"><span class="dot" style="background:{colour}"></span>{name}</div>'
        f'<div class="sub">Peaks at AQI {peak:.0f} around {html.escape(to_local(peak_time, "%H:%M"))}. {advice}</div>'
        f'<div class="strip">{"".join(pills)}</div>'
        f'<div class="sub">Each pill shows the hour, AQI and temperature.</div></div>',
        unsafe_allow_html=True,
    )


def style_chart(fig):
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Figtree, sans-serif", color="#e8eefc"), hovermode="x unified")
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#26355c")
    return fig


SPLASH_LINES = ["Preparing your experience...", "Fetching live weather data...", "Checking air quality...",
                "Running the forecast models...", "Almost ready..."]


def splash_html(animate=True):
    """Start-up screen: the picture app/assets/splash_clean.jpg (no loader in it) covering the whole screen,
    with a turning loader ring and loading lines that change every second or so."""
    import math
    photo = Path(__file__).parent / "assets" / "splash_clean.jpg"
    img = ""
    if photo.exists():
        img = f"--img:url(data:image/jpeg;base64,{base64.b64encode(photo.read_bytes()).decode()});"
    dots = "".join(
        f'<circle cx="{50 + 39 * math.sin(i * math.pi / 4):.1f}" cy="{50 - 39 * math.cos(i * math.pi / 4):.1f}" '
        f'r="{9 - i * 0.65:.1f}" fill="{"#5cc0ff" if i < 5 else "#2a86ff"}"/>' for i in range(8))
    step = 1.2                                              # seconds per line
    total = step * len(SPLASH_LINES)
    lines = "".join(f'<span style="animation-delay:{i * step}s">{html.escape(t)}</span>' for i, t in enumerate(SPLASH_LINES))
    out = "animation:splashout .7s 3.2s forwards;" if animate else ""
    return (f'<style>@keyframes splashout{{to{{opacity:0;visibility:hidden}}}}@keyframes splspin{{to{{transform:rotate(360deg)}}}}'
            f'@keyframes splline{{0%{{opacity:0;transform:translateY(6px)}}4%,{100 / len(SPLASH_LINES) - 4:.1f}%{{opacity:1;transform:none}}'
            f'{100 / len(SPLASH_LINES):.1f}%,100%{{opacity:0}}}}'
            f'[data-testid="stHeader"]{{visibility:hidden}}'
            f'.spl{{--wb:max(100vw,177.78vh);--hb:max(56.25vw,100vh);position:fixed;inset:0;z-index:99999;overflow:hidden;'
            f'background:#17265a;{img}{out}}}'
            # the picture fills the screen; extra height is cropped mostly from the bottom so the logo stays in view
            f'.spl .box{{position:absolute;width:var(--wb);height:var(--hb);left:calc((100vw - var(--wb)) / 2);'
            f'top:calc((100vh - var(--hb)) * .15);background:var(--img) center/100% 100% no-repeat;font-size:calc(var(--wb) * .0158)}}'
            f'.spl .ring{{position:absolute;left:{(242.8 - 43) / 1672 * 100:.2f}%;top:{(766 - 43) / 941 * 100:.2f}%;'
            f'width:5.1%;height:9.1%;animation:splspin 1.1s linear infinite}}'
            f'.spl .ring svg{{width:100%;height:100%}}'
            f'.spl .tx{{position:absolute;left:19%;top:80.1%;height:2.4em;width:40%;color:#eaf2ff;'
            f'font-family:Figtree,"Segoe UI",Inter,sans-serif;font-weight:400;white-space:nowrap}}'
            f'.spl .tx span{{position:absolute;left:0;top:0;opacity:0;animation:splline {total}s infinite}}'
            f'</style><div class="spl"><div class="box"><div class="ring"><svg viewBox="0 0 100 100">{dots}</svg></div>'
            f'<div class="tx">{lines}</div></div></div>')


def splash():
    """Show the start-up screen once per browser session; it fades out by itself."""
    if not st.session_state.get("splash_done"):
        st.session_state["splash_done"] = True
        st.markdown(splash_html(), unsafe_allow_html=True)