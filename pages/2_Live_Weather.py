"""Live Weather Monitoring page backed by Open-Meteo (no key required) + honest Demo fallback."""

from __future__ import annotations

import html
import pandas as pd
import streamlit as st

from config import CITIES, get_settings
from ml.predict import predict_fog_risk
from services.weather_service import get_all_monitored_cities_weather, get_city_weather
from ui.charts import make_hourly_trend_chart, make_visibility_hourly_chart
from ui.components import (
    render_hero,
    render_mode_banner,
    render_sidebar_brand,
    risk_badge_html,
)
from ui.theme import inject_theme

try:
    st.set_page_config(page_title="Live Weather — FogSense AI", page_icon="F", layout="wide")
except Exception:
    pass

inject_theme()
render_sidebar_brand()

render_hero(
    eyebrow="Live Meteorological Feed · Open-Meteo API",
    title="Live Winter Weather Monitoring",
    subtitle=(
        "Track current temperature, dew point, humidity, wind speed, surface pressure, and visibility across "
        "North India cities or search any town worldwide."
    ),
    bg_image="india_fog_corridor_web.jpg",
    pills=["No API Key Required", "24-Hour Outlook", "Honest Live vs Sample Labels"],
)

c1, c2, c3 = st.columns([2.0, 2.2, 1.0])
with c1:
    preset = st.selectbox("Quick City Select", options=list(CITIES.keys()), index=0)
with c2:
    query = st.text_input("Search Any City / Town", placeholder="e.g., Varanasi, Shimla, Noida, Bathinda")
with c3:
    st.markdown("<div style='height:1.72rem'></div>", unsafe_allow_html=True)
    refresh = st.button("Refresh Feed", type="primary", width="stretch")

if refresh:
    st.cache_data.clear()

target_city = query.strip() if query.strip() else preset


@st.cache_data(ttl=300, show_spinner=False)
def _fetch_city(name: str):
    return get_city_weather(name)


@st.cache_data(ttl=300, show_spinner=False)
def _fetch_all():
    return get_all_monitored_cities_weather()


with st.spinner(f"Fetching weather for {target_city}..."):
    weather = _fetch_city(target_city)

render_mode_banner(weather_is_live=weather.get("is_live"))

if weather.get("error"):
    st.error(weather["error"])
    st.stop()

if not weather.get("is_live"):
    st.warning(
        f"**DEMO MODE WEATHER:** {weather.get('warning', 'Live API unavailable. Showing clearly labelled sample data.')}"
    )

pred = predict_fog_risk(
    {
        "temperature_c": weather["temperature_c"],
        "dew_point_c": weather["dew_point_c"],
        "humidity_pct": weather["humidity_pct"],
        "wind_speed_kmh": weather["wind_speed_kmh"],
        "pressure_hpa": weather["pressure_hpa"],
        "hour_of_day": weather.get("hour_of_day", 6),
        "month": weather.get("month", 1),
    },
    city=weather["city"],
    measured_visibility_m=weather.get("visibility_m"),
)

# Current header strip
h1, h2 = st.columns([2.0, 1.0])
with h1:
    st.markdown(
        f'<h3 style="margin-bottom:0.15rem;">{html.escape(weather["city"])} '
        f'<span style="font-size:0.92rem; opacity:0.72; font-weight:400;">'
        f'{html.escape(str(weather.get("state", "")))} · {weather["latitude"]:.2f}°N, {weather["longitude"]:.2f}°E'
        '</span></h3>',
        unsafe_allow_html=True,
    )
    st.caption(
        f"Source: **{weather.get('source_label')}** · Observation: `{weather.get('observed_at')}` · "
        f"Fetched UTC: `{str(weather.get('fetched_at'))[:19]}`"
    )
with h2:
    st.markdown(
        f'<div style="text-align:right; padding-top:0.8rem;">{risk_badge_html(pred["risk_level"], "ML Risk: ")}</div>',
        unsafe_allow_html=True,
    )

vis_display = f"{weather['visibility_m']:.0f} m" if weather.get("visibility_m") is not None else "N/A"
spread = weather["temperature_c"] - weather["dew_point_c"]
status_lbl = "Live" if weather.get("is_live") else "Sample"

st.markdown(
    '<div class="fs-kpi-grid">'
    f'<div class="fs-card"><div class="fs-kpi-label">Temperature</div><div class="fs-kpi-value">{weather["temperature_c"]:.1f}°C</div><div class="fs-kpi-sub">Dew pt {weather["dew_point_c"]:.1f}°C</div></div>'
    f'<div class="fs-card"><div class="fs-kpi-label">Humidity</div><div class="fs-kpi-value">{weather["humidity_pct"]:.0f}%</div><div class="fs-kpi-sub">Spread {spread:.1f}°C</div></div>'
    f'<div class="fs-card"><div class="fs-kpi-label">Wind Speed</div><div class="fs-kpi-value">{weather["wind_speed_kmh"]:.1f} km/h</div><div class="fs-kpi-sub">10 m surface</div></div>'
    f'<div class="fs-card"><div class="fs-kpi-label">Pressure</div><div class="fs-kpi-value">{weather["pressure_hpa"]:.1f}</div><div class="fs-kpi-sub">hPa surface</div></div>'
    f'<div class="fs-card"><div class="fs-kpi-label">Visibility</div><div class="fs-kpi-value">{html.escape(vis_display)}</div><div class="fs-kpi-sub">{html.escape(str(pred.get("measured_visibility_band") or "Observed"))}</div></div>'
    f'<div class="fs-card"><div class="fs-kpi-label">Condition</div><div class="fs-kpi-value" style="font-size:1.15rem; white-space:normal;">{html.escape(str(weather.get("condition", "—")))}</div><div class="fs-kpi-sub">{status_lbl} feed</div></div>'
    '</div>',
    unsafe_allow_html=True,
)

settings = get_settings()
st.plotly_chart(make_hourly_trend_chart(weather.get("hourly", [])), width="stretch")
st.plotly_chart(
    make_visibility_hourly_chart(weather.get("hourly", []), threshold_m=settings.alert_visibility_threshold_m),
    width="stretch",
)

st.markdown('<div class="fs-divider"></div>', unsafe_allow_html=True)
st.markdown('<div class="fs-section-title">All Monitored North India Cities</div>', unsafe_allow_html=True)

with st.spinner("Scanning monitored corridor cities..."):
    all_w = _fetch_all()

rows = []
for w in all_w:
    if w.get("error"):
        continue
    cp = predict_fog_risk(
        {
            "temperature_c": w["temperature_c"],
            "dew_point_c": w["dew_point_c"],
            "humidity_pct": w["humidity_pct"],
            "wind_speed_kmh": w["wind_speed_kmh"],
            "pressure_hpa": w["pressure_hpa"],
            "hour_of_day": w.get("hour_of_day", 6),
            "month": w.get("month", 1),
        },
        city=w["city"],
        measured_visibility_m=w.get("visibility_m"),
    )
    rows.append(
        {
            "City": w["city"],
            "State": w.get("state", ""),
            "Temp (°C)": w["temperature_c"],
            "Dew Pt (°C)": w["dew_point_c"],
            "RH (%)": w["humidity_pct"],
            "Wind (km/h)": w["wind_speed_kmh"],
            "Pressure (hPa)": w["pressure_hpa"],
            "Observed Vis (m)": w.get("visibility_m"),
            "Observed Band": cp.get("measured_visibility_band") or "N/A",
            "ML Fog Risk": cp["risk_level"],
            "ML Confidence": f"{cp['confidence']*100:.1f}%",
            "Condition": w.get("condition", ""),
            "Data Source": "LIVE" if w.get("is_live") else "DEMO SAMPLE",
        }
    )

st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
