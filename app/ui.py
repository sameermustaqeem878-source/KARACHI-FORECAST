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
    return ('<style>[data-testid="stSidebar"] {background:linear-gradient(rgba(10,16,36,.45),rgba(10,16,36,.05)),'
            f'url("{url}") bottom center/cover no-repeat,#0f1830}}'
            '[data-testid="stSidebarUserContent"] {padding-bottom:190px}'
            '[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap:.4rem}'
            '[data-testid="stSidebar"] button {min-height:34px;padding-top:2px;padding-bottom:2px}'
            '[data-testid="stSidebar"] button[kind="secondary"] {background:transparent;border-color:transparent;box-shadow:none}'
            '[data-testid="stSidebar"] button[kind="secondary"]:hover {background:rgba(77,159,255,.15)}'
            '[data-testid="stSidebar"] button[kind="primary"] {background:#1d4f9e;border-color:#1d4f9e}'
            '[data-testid="stSidebar"] button, [data-testid="stSidebar"] button > div {justify-content:flex-start;text-align:left}'
            '</style>')


def band(aqi):
    return next(b for b in BANDS if aqi <= b[0])


def setup():
    st.markdown(CSS + _backdrop(), unsafe_allow_html=True)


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