"""Interactive North India Fog Risk Map with Forecast Horizon, Filter & City Comparison."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import CITIES, RISK_COLORS, RISK_LEVELS
from services.forecast_service import forecast_fog_horizons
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
        "Monitor current observed conditions and forecast fog severity across major Indo-Gangetic corridors "
        "(Current, +3h, +6h, +12h), filter risk tiers, and compare cities side by side."
    ),
    bg_image="hero_fog_highway_web.jpg",
    pills=["10 Monitored Cities", "Forecast Horizon Toggle", "Observed vs Predicted"],
)

ctrl1, ctrl2, ctrl3 = st.columns([1.8, 1.2, 0.8])
with ctrl1:
    layer_mode = st.radio(
        "Map Marker Layer",
        options=["Model-Predicted Fog Risk (ML)", "Observed Visibility Band (Measured)"],
        horizontal=True,
    )
with ctrl2:
    horizon = st.selectbox(
        "Forecast Horizon",
        options=[0, 3, 6, 12],
        format_func=lambda h: "Current" if h == 0 else f"+{h}h Forecast",
    )
with ctrl3:
    st.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
    if st.button("Refresh", width="stretch"):
        st.cache_data.clear()

risk_filter = st.multiselect(
    "Filter Displayed Risk Levels",
    options=RISK_LEVELS,
    default=RISK_LEVELS,
)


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
    fc = forecast_fog_horizons(w["city"], horizons=[horizon], weather_override=w)
    if not fc.get("points"):
        continue
    pt = fc["points"][0]
    vis_m = pt.get("weather_visibility_m")
    if vis_m is None:
        obs_band = "N/A"
    elif vis_m < 200:
        obs_band = "SEVERE RISK"
    elif vis_m < 500:
        obs_band = "HIGH RISK"
    elif vis_m < 1000:
        obs_band = "MODERATE RISK"
    else:
        obs_band = "LOW RISK"

    display_risk = pt["predicted_risk"] if "Model-Predicted" in layer_mode else (obs_band if obs_band != "N/A" else pt["predicted_risk"])
    vis_text = f"{vis_m:.0f} m" if vis_m is not None else "Not reported"
    src_kind = "Forecast (Open-Meteo)" if (pt["is_forecast"] and w.get("is_live")) else ("LIVE (Open-Meteo)" if w.get("is_live") else "DEMO SAMPLE")

    records.append(
        {
            "city": w["city"],
            "state": CITIES.get(w["city"], {}).get("state", w.get("state", "")),
            "corridor": CITIES.get(w["city"], {}).get("corridor", ""),
            "latitude": w["latitude"],
            "longitude": w["longitude"],
            "model_risk": pt["predicted_risk"],
            "observed_band": obs_band,
            "display_risk": display_risk,
            "marker_size": size_map.get(display_risk, 18),
            "confidence_pct": round(pt["confidence"] * 100.0, 1),
            "vis_text": vis_text,
            "temp_c": pt["temperature_c"],
            "humidity_pct": pt["humidity_pct"],
            "wind_kmh": pt["wind_speed_kmh"],
            "timestamp": pt["timestamp"],
            "source_label": src_kind,
        }
    )

full_df = pd.DataFrame(records)
map_df = full_df[full_df["display_risk"].isin(risk_filter)] if not full_df.empty and risk_filter else full_df
counts = full_df["display_risk"].value_counts().to_dict() if not full_df.empty else {}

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
    st.plotly_chart(make_risk_map_figure(map_df), width="stretch", theme=None)
    st.caption(
        "Layer transparency: **Model-Predicted Fog Risk** uses only meteorological inputs (zero visibility leakage). "
        "**Forecast horizons (+3h/+6h/+12h)** run forecast weather inputs through the selected model."
    )

    # Quick City Comparison
    if len(full_df) >= 2:
        st.markdown('<div class="fs-section-title">Side-by-Side City Comparison</div>', unsafe_allow_html=True)
        cc1, cc2 = st.columns(2)
        city_opts = full_df["city"].tolist()
        with cc1:
            c_left = st.selectbox("City A", options=city_opts, index=0, key="map_cmp_a")
        with cc2:
            c_right = st.selectbox("City B", options=city_opts, index=min(1, len(city_opts) - 1), key="map_cmp_b")
        cmp_df = full_df[full_df["city"].isin([c_left, c_right])][
            ["city", "model_risk", "confidence_pct", "observed_band", "vis_text", "temp_c", "humidity_pct", "wind_kmh", "source_label"]
        ]
        st.dataframe(cmp_df, width="stretch", hide_index=True)

    st.markdown('<div class="fs-section-title">All Corridor Cities — Observed vs. Model-Predicted</div>', unsafe_allow_html=True)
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
                "timestamp",
                "source_label",
            ]
        ].rename(
            columns={
                "city": "City",
                "corridor": "Highway Corridor",
                "model_risk": "ML Predicted Risk",
                "confidence_pct": "Confidence (%)",
                "observed_band": "Observed Vis Band",
                "vis_text": "Visibility",
                "temp_c": "Temp (°C)",
                "humidity_pct": "RH (%)",
                "wind_kmh": "Wind (km/h)",
                "timestamp": "Timestamp",
                "source_label": "Data Source",
            }
        ),
        width="stretch",
        hide_index=True,
    )
