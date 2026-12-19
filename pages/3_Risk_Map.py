"""Interactive North India Fog Risk Map distinguishing observed vs predicted risk."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import CITIES, RISK_COLORS
from ml.predict import predict_fog_risk
from services.weather_service import get_all_monitored_cities_weather
from ui.charts import make_risk_map_figure
from ui.components import render_hero, render_mode_banner, render_sidebar_brand
from ui.theme import inject_theme

try:
    st.set_page_config(page_title="Risk Map — FogSense AI", page_icon="F", layout="wide")
except Exception:
    pass

inject_theme()
render_sidebar_brand()

render_hero(
    eyebrow="Geospatial Corridor Intelligence · North India",
    title="Interactive Winter Fog Risk Map",
    subtitle=(
        "Monitor fog severity across major Indo-Gangetic transport corridors. "
        "Switch cleanly between ML model-predicted fog risk and observed visibility bands."
    ),
    bg_image="hero_fog_highway_web.jpg",
    pills=["10 Monitored Cities", "NH-44 · NH-48 · Yamuna Exp", "Observed vs Predicted Toggle"],
)

ctrl1, ctrl2 = st.columns([2.2, 1.0])
with ctrl1:
    layer_mode = st.radio(
        "Map Marker Layer",
        options=["Model-Predicted Fog Risk (ML)", "Observed Visibility Band (Measured)"],
        horizontal=True,
    )
with ctrl2:
    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    if st.button("Refresh", width="stretch"):
        st.cache_data.clear()


@st.cache_data(ttl=300, show_spinner=False)
def _load_corridor_map():
    return get_all_monitored_cities_weather()


with st.spinner("Building North India fog risk map..."):
    weather_list = _load_corridor_map()

any_live = any(w.get("is_live") for w in weather_list)
render_mode_banner(weather_is_live=any_live)

size_map = {"LOW RISK": 15, "MODERATE RISK": 19, "HIGH RISK": 24, "SEVERE RISK": 29}
records = []
for w in weather_list:
    if w.get("error"):
        continue
    pred = predict_fog_risk(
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
    obs_band = pred.get("measured_visibility_band") or pred["risk_level"]
    display_risk = pred["risk_level"] if "Model-Predicted" in layer_mode else obs_band
    vis_text = f"{w['visibility_m']:.0f} m" if w.get("visibility_m") is not None else "Not reported"

    records.append(
        {
            "city": w["city"],
            "state": CITIES.get(w["city"], {}).get("state", w.get("state", "")),
            "corridor": CITIES.get(w["city"], {}).get("corridor", ""),
            "latitude": w["latitude"],
            "longitude": w["longitude"],
            "model_risk": pred["risk_level"],
            "observed_band": pred.get("measured_visibility_band") or "N/A",
            "display_risk": display_risk,
            "marker_size": size_map.get(display_risk, 18),
            "confidence_pct": round(pred["confidence"] * 100.0, 1),
            "vis_text": vis_text,
            "temp_c": w["temperature_c"],
            "humidity_pct": w["humidity_pct"],
            "wind_kmh": w["wind_speed_kmh"],
            "source_label": "LIVE (Open-Meteo)" if w.get("is_live") else "DEMO SAMPLE",
        }
    )

map_df = pd.DataFrame(records)
counts = map_df["display_risk"].value_counts().to_dict() if not map_df.empty else {}

st.markdown(
    '<div class="fs-kpi-grid">'
    f'<div class="fs-card"><div class="fs-kpi-label">Low Risk</div><div class="fs-kpi-value">{counts.get("LOW RISK", 0)}</div><div class="fs-kpi-sub" style="color:{RISK_COLORS["LOW RISK"]};">Green markers</div></div>'
    f'<div class="fs-card"><div class="fs-kpi-label">Moderate Risk</div><div class="fs-kpi-value">{counts.get("MODERATE RISK", 0)}</div><div class="fs-kpi-sub" style="color:{RISK_COLORS["MODERATE RISK"]};">Yellow markers</div></div>'
    f'<div class="fs-card"><div class="fs-kpi-label">High Risk</div><div class="fs-kpi-value">{counts.get("HIGH RISK", 0)}</div><div class="fs-kpi-sub" style="color:{RISK_COLORS["HIGH RISK"]};">Orange markers</div></div>'
    f'<div class="fs-card"><div class="fs-kpi-label">Severe Risk</div><div class="fs-kpi-value">{counts.get("SEVERE RISK", 0)}</div><div class="fs-kpi-sub" style="color:{RISK_COLORS["SEVERE RISK"]};">Red markers</div></div>'
    '</div>',
    unsafe_allow_html=True,
)

if not map_df.empty:
    st.plotly_chart(make_risk_map_figure(map_df), width="stretch")
    st.caption(
        "Layer transparency: **Model-Predicted Fog Risk** uses only meteorological drivers (zero visibility leakage). "
        "**Observed Visibility Band** classifies the raw measured visibility reported by the weather source."
    )

    st.markdown('<div class="fs-section-title">Observed vs. Model-Predicted Comparison</div>', unsafe_allow_html=True)
    st.dataframe(
        map_df[
            [
                "city",
                "corridor",
                "model_risk",
                "confidence_pct",
                "observed_band",
                "vis_text",
                "temp_c",
                "humidity_pct",
                "wind_kmh",
                "source_label",
            ]
        ].rename(
            columns={
                "city": "City",
                "corridor": "Highway Corridor",
                "model_risk": "ML Predicted Risk",
                "confidence_pct": "Confidence (%)",
                "observed_band": "Observed Vis Band",
                "vis_text": "Measured Visibility",
                "temp_c": "Temp (°C)",
                "humidity_pct": "RH (%)",
                "wind_kmh": "Wind (km/h)",
                "source_label": "Weather Source",
            }
        ),
        width="stretch",
        hide_index=True,
    )
