"""FogSense AI — Main Entrypoint & Home Overview Dashboard.

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

import html
import pandas as pd
import streamlit as st

from config import CITIES, RISK_COLORS
from ml.predict import load_saved_metrics, predict_fog_risk
from services.alert_service import list_alerts
from services.history_service import list_predictions
from services.weather_service import get_city_weather
from ui.assets import get_asset_path
from ui.charts import make_history_trend_chart, make_probability_bar_chart, make_risk_gauge
from ui.components import (
    render_factor_explanations,
    render_hero,
    render_kpi_card,
    render_mode_banner,
    render_risk_panel,
    render_sidebar_brand,
    render_winter_driving_guide,
    risk_badge_html,
)
from ui.theme import inject_theme

_icon_path = get_asset_path("fogsense_logo_clean.png")
st.set_page_config(
    page_title="FogSense AI — Winter Fog & Road Safety Intelligence",
    page_icon=str(_icon_path) if _icon_path.exists() else "F",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_theme()


@st.cache_data(ttl=300, show_spinner=False)
def _load_weather_cached(city: str):
    return get_city_weather(city)


def render_overview_page() -> None:
    render_sidebar_brand()
    render_hero(
        eyebrow="AWS Winter Hackathon · Road Safety Intelligence Platform",
        title="FogSense AI",
        subtitle=(
            "Smarter predictions for safer winter journeys. Real-time fog severity modeling, "
            "24-hour route departure planning, bilingual AI safety coaching, and deduplicated alerts."
        ),
        bg_image="hero_fog_highway_web.jpg",
        pills=[
            "Dark / Light Mode",
            "Live Open-Meteo Feed",
            "24h Route Planner",
            "English & हिंदी Copilot",
        ],
    )

    # Location search & quick switcher
    search_col1, search_col2, search_col3 = st.columns([2.0, 2.0, 1.1])
    with search_col1:
        selected_preset = st.selectbox(
            "Monitored Corridor City",
            options=list(CITIES.keys()),
            index=0,
            key="home_preset_city",
        )
    with search_col2:
        custom_city = st.text_input(
            "Or Search Any Location",
            placeholder="e.g., Noida, Patiala, Gurugram, Shimla...",
            key="home_custom_city",
        )
    with search_col3:
        st.markdown("<div style='height:1.72rem'></div>", unsafe_allow_html=True)
        refresh_btn = st.button("Refresh", type="primary", width="stretch")

    active_city = custom_city.strip() if custom_city.strip() else selected_preset

    if refresh_btn:
        st.cache_data.clear()

    with st.spinner(f"Fetching weather and running ML fog-risk assessment for {active_city}..."):
        weather = _load_weather_cached(active_city)

    if weather.get("error"):
        render_mode_banner(weather_is_live=False)
        st.error(weather["error"])
        return

    prediction = predict_fog_risk(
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

    render_mode_banner(weather_is_live=weather.get("is_live"))

    # Responsive KPI row
    vis_val = f"{weather['visibility_m']:.0f} m" if weather.get("visibility_m") is not None else "N/A"
    spread = weather["temperature_c"] - weather["dew_point_c"]
    risk_short = prediction["risk_level"].replace(" RISK", "")
    risk_accent = RISK_COLORS.get(prediction["risk_level"], "#38BDF8")
    vis_band_txt = prediction["measured_visibility_band"] or "Not reported"
    cond_txt = str(weather.get("condition", ""))

    kpi_grid_html = (
        '<div class="fs-kpi-grid">'
        '<div class="fs-card"><div class="fs-kpi-label">Predicted Fog Risk</div>'
        f'<div class="fs-kpi-value">{html.escape(risk_short)}</div>'
        f'<div class="fs-kpi-sub" style="color:{risk_accent};">{prediction["confidence"]*100:.1f}% model confidence</div></div>'
        f'<div class="fs-card"><div class="fs-kpi-label">Measured Visibility</div>'
        f'<div class="fs-kpi-value">{html.escape(vis_val)}</div>'
        f'<div class="fs-kpi-sub">Observed · {html.escape(vis_band_txt)}</div></div>'
        '<div class="fs-card"><div class="fs-kpi-label">Temperature / Spread</div>'
        f'<div class="fs-kpi-value">{weather["temperature_c"]:.1f}°C</div>'
        f'<div class="fs-kpi-sub">Dew pt {weather["dew_point_c"]:.1f}°C (Δ {spread:.1f}°C)</div></div>'
        '<div class="fs-card"><div class="fs-kpi-label">Humidity</div>'
        f'<div class="fs-kpi-value">{weather["humidity_pct"]:.0f}%</div>'
        f'<div class="fs-kpi-sub">{html.escape(cond_txt)}</div></div>'
        '<div class="fs-card"><div class="fs-kpi-label">Wind &amp; Pressure</div>'
        f'<div class="fs-kpi-value">{weather["wind_speed_kmh"]:.1f} km/h</div>'
        f'<div class="fs-kpi-sub">{weather["pressure_hpa"]:.0f} hPa surface</div></div>'
        '</div>'
    )
    st.markdown(kpi_grid_html, unsafe_allow_html=True)

    # Row 1: Prominent Risk Panel + Plain-English Key Drivers
    left_col, right_col = st.columns([1.15, 1.0])
    with left_col:
        render_risk_panel(prediction)
    with right_col:
        st.markdown('<div class="fs-section-title">Key Prediction Drivers</div>', unsafe_allow_html=True)
        render_factor_explanations(prediction.get("factor_explanations", []))
        st.caption(
            "Anti-leakage guarantee: Measured visibility is **excluded** from ML model features and shown "
            "separately as an observed safety check."
        )

    # Row 2: Full-width Gauge & Class Probabilities (no clipping on narrower panes!)
    g1, g2 = st.columns([1.0, 1.25])
    with g1:
        st.plotly_chart(
            make_risk_gauge(prediction["risk_level"], prediction["confidence"]),
            width="stretch",
        )
    with g2:
        st.plotly_chart(
            make_probability_bar_chart(prediction["probabilities"]),
            width="stretch",
        )

    st.markdown('<div class="fs-divider"></div>', unsafe_allow_html=True)

    # Corridor Quick Watch
    st.markdown('<div class="fs-section-title">North India Corridor Quick Watch</div>', unsafe_allow_html=True)
    corridor_cities = ["Delhi", "Agra", "Chandigarh", "Amritsar", "Lucknow", "Jaipur"]
    corridor_cards = []
    for cname in corridor_cities:
        cw = _load_weather_cached(cname)
        cp = predict_fog_risk(
            {
                "temperature_c": cw["temperature_c"],
                "dew_point_c": cw["dew_point_c"],
                "humidity_pct": cw["humidity_pct"],
                "wind_speed_kmh": cw["wind_speed_kmh"],
                "pressure_hpa": cw["pressure_hpa"],
                "hour_of_day": cw.get("hour_of_day", 6),
                "month": cw.get("month", 1),
            },
            city=cname,
            measured_visibility_m=cw.get("visibility_m"),
        )
        vis_txt = f"{cw['visibility_m']:.0f} m" if cw.get("visibility_m") is not None else "N/A"
        src_dot = "#16A34A" if cw.get("is_live") else "#D97706"
        src_txt = "LIVE" if cw.get("is_live") else "DEMO SAMPLE"
        corridor_cards.append(
            '<div class="fs-card" style="padding:0.92rem 1rem;">'
            '<div style="display:flex; justify-content:space-between; align-items:center;">'
            f'<span style="font-weight:700; font-size:0.96rem;">{html.escape(cname)}</span>'
            f'<span style="font-size:0.68rem; color:{src_dot}; font-weight:700;">● {src_txt}</span>'
            '</div>'
            f'<div style="margin:0.46rem 0;">{risk_badge_html(cp["risk_level"])}</div>'
            f'<div style="font-size:0.78rem; opacity:0.85;">Vis: <b>{vis_txt}</b> · {cw["temperature_c"]:.1f}°C · {cw["humidity_pct"]:.0f}% RH</div>'
            '</div>'
        )
    st.markdown(f'<div class="fs-corridor-grid">{"".join(corridor_cards)}</div>', unsafe_allow_html=True)

    st.markdown('<div class="fs-divider"></div>', unsafe_allow_html=True)

    # Humanized Visual Story & Safe Driving Guide
    st.markdown('<div class="fs-section-title">Designed for Real Winter Mornings</div>', unsafe_allow_html=True)
    story_l, story_r = st.columns([1.05, 1.0])
    with story_l:
        from ui.components import render_story_image

        render_story_image(
            "commuter_safety_hero_web.jpg",
            "Before you step out into the morning fog: check your route window over chai.",
            max_height_px=250,
        )
    with story_r:
        st.markdown(
            '<div class="fs-card" style="display:flex; flex-direction:column; justify-content:center; padding:1.35rem 1.5rem;">'
            '<div class="fs-kpi-label">Why FogSense AI Matters</div>'
            '<div style="font-size:1.18rem; font-weight:800; margin-bottom:0.45rem; line-height:1.25;">Plan ahead before visibility disappears.</div>'
            '<div style="font-size:0.86rem; line-height:1.55; opacity:0.88;">'
            'Instead of guessing whether dawn fog will lift on the Yamuna Expressway or NH-44, FogSense AI '
            'gives families and logistics teams a clear 24-hour departure window, honest measured-vs-predicted '
            'risk, and friendly bilingual (English &amp; हिंदी) guidance.'
            '</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
        st.page_link("pages/8_Route_Planner.py", label="Open Smart Route Planner →", icon=":material/alt_route:", width="stretch")

    st.markdown('<div class="fs-divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="fs-section-title">Human-First Winter Driving Guide</div>', unsafe_allow_html=True)
    render_winter_driving_guide()

    st.markdown('<div class="fs-divider"></div>', unsafe_allow_html=True)

    # Historical Trends & Recent Alerts
    b1, b2 = st.columns([1.35, 1.0])
    history = list_predictions(limit=150)
    hist_df = pd.DataFrame(history)
    alerts = list_alerts(limit=5)
    metrics = load_saved_metrics()

    with b1:
        st.plotly_chart(make_history_trend_chart(hist_df), width="stretch")

    with b2:
        st.markdown('<div class="fs-section-title">Recent Fog Alerts &amp; Model Stats</div>', unsafe_allow_html=True)
        if alerts:
            for al in alerts[:3]:
                sev = al.get("severity", "HIGH")
                s_color = "#EF4444" if sev == "CRITICAL" else "#F97316"
                row = (
                    f'<div class="fs-factor-row" style="border-left:3px solid {s_color};">'
                    f'<div style="font-size:0.84rem; font-weight:700;">{html.escape(str(al.get("city")))} · '
                    f'<span style="color:{s_color};">{html.escape(sev)}</span></div>'
                    f'<div style="font-size:0.76rem; opacity:0.85;">{html.escape(str(al.get("reason")))}</div>'
                    f'<div style="font-size:0.70rem; opacity:0.68; margin-top:2px;">{html.escape(str(al.get("timestamp", ""))[:19])} UTC · {html.escape(str(al.get("delivery_channel")))}</div>'
                    '</div>'
                )
                st.markdown(row, unsafe_allow_html=True)
        else:
            st.info("No alerts dispatched yet. Visit **Fog Prediction** or **Alert Centre** to evaluate thresholds.")

        if metrics:
            m1, m2 = st.columns(2)
            with m1:
                render_kpi_card("Model Test Acc", f"{metrics['accuracy']*100:.1f}%", "No-leakage split")
            with m2:
                render_kpi_card("Within-1-Tier", f"{metrics['within_one_tier_accuracy']*100:.1f}%", f"Macro F1: {metrics['macro_f1']:.2f}", "#16A34A")

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
    q1, q2, q3, q4 = st.columns(4)
    with q1:
        st.page_link("pages/8_Route_Planner.py", label="Plan Safe Route →", icon=":material/alt_route:", width="stretch")
    with q2:
        st.page_link("pages/1_Fog_Prediction.py", label="What-If Simulator →", icon=":material/psychology:", width="stretch")
    with q3:
        st.page_link("pages/4_AI_Safety_Assistant.py", label="AI Copilot (EN/हि) →", icon=":material/smart_toy:", width="stretch")
    with q4:
        st.page_link("pages/7_About_Project.py", label="AWS Architecture →", icon=":material/hub:", width="stretch")


# Clean, grouped multipage navigation
nav = st.navigation(
    {
        "Monitoring": [
            st.Page(render_overview_page, title="Overview", icon=":material/dashboard:", default=True),
            st.Page("pages/8_Route_Planner.py", title="Route Planner", icon=":material/alt_route:"),
            st.Page("pages/2_Live_Weather.py", title="Live Weather", icon=":material/partly_cloudy_day:"),
            st.Page("pages/3_Risk_Map.py", title="Risk Map", icon=":material/map:"),
        ],
        "AI & Safety": [
            st.Page("pages/1_Fog_Prediction.py", title="Fog Prediction", icon=":material/psychology:"),
            st.Page("pages/9_RL_Optimizer.py", title="RL Optimizer (Exp.)", icon=":material/route:"),
            st.Page("pages/4_AI_Safety_Assistant.py", title="AI Safety Assistant", icon=":material/smart_toy:"),
            st.Page("pages/6_Alert_Centre.py", title="Alert Centre", icon=":material/notifications_active:"),
        ],
        "Insights & Cloud": [
            st.Page("pages/5_Historical_Analytics.py", title="Historical Analytics", icon=":material/analytics:"),
            st.Page("pages/10_Settings.py", title="Settings", icon=":material/settings:"),
            st.Page("pages/7_About_Project.py", title="About Project", icon=":material/hub:"),
        ],
    }
)
nav.run()
