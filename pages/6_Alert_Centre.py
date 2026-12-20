"""Alert Centre & FogSense Sentinel — Proactive Automated Early Warning System."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from aws.sns_service import SNSService
from config import CITIES, get_settings
from ml.predict import predict_fog_risk
from services.alert_service import evaluate_and_dispatch_alert, list_alerts
from services.sentinel_service import run_sentinel_scan
from services.weather_service import get_city_weather
from ui.components import (
    render_hero,
    render_mode_banner,
    render_sidebar_brand,
    render_story_image,
)
from ui.theme import inject_theme

try:
    st.set_page_config(page_title="Alert Centre — FogSense AI", page_icon="F", layout="wide")
except Exception:
    pass

inject_theme()
aws_status = render_sidebar_brand()

render_hero(
    eyebrow="FogSense Sentinel · EventBridge + Lambda + DynamoDB + SNS",
    title="Sentinel Early Warning Centre",
    subtitle=(
        "Proactively monitor all North India corridors for both active HIGH/SEVERE fog and rising "
        "6-hour trajectories, with cooldown deduplication and Amazon SNS email alerts."
    ),
    bg_image="smart_highway_sensors_web.jpg",
    pills=["EventBridge 30-Min Scan", "Rising-Risk Detection", "SNS Cooldown Dedup"],
)
render_mode_banner()

settings = get_settings()
sns_active = aws_status["services"]["sns"]["active"]

if not sns_active:
    st.info(
        "**DEMO MODE:** Amazon SNS topic is not connected. Sentinel scans run locally across live/sample weather "
        "and log alerts to `data/local_alerts.json` without claiming emails were sent."
    )

# FogSense Sentinel Automated Corridor Scan Section
st.markdown('<div class="fs-section-title">FogSense Sentinel — Automated Corridor Scan</div>', unsafe_allow_html=True)
st.caption(
    "Production AWS Flow: `Open-Meteo` → `Amazon EventBridge (rate: 30 min)` → `AWS Lambda (aws/sentinel_lambda.py)` "
    "→ `ML Forecast (+1h..+12h)` → `DynamoDB` → `Deduplication Engine` → `Amazon SNS Email`."
)
sc1, sc2, sc3 = st.columns([1.4, 1.0, 1.0])
with sc1:
    scan_cities = st.multiselect("Cities to Monitor", options=list(CITIES.keys()), default=["Delhi", "Agra", "Chandigarh", "Amritsar", "Lucknow"])
with sc2:
    sen_vis = st.number_input("Visibility Threshold (m)", min_value=100, max_value=1500, value=int(settings.alert_visibility_threshold_m), step=50)
with sc3:
    sen_cool = st.number_input("Cooldown (min)", min_value=0, max_value=240, value=int(settings.alert_cooldown_minutes), step=15)

if st.button("Run Sentinel Scan Now", type="primary"):
    with st.spinner("Running proactive FogSense Sentinel scan across selected corridors..."):
        scan_summary = run_sentinel_scan(
            cities=scan_cities or list(CITIES.keys()),
            visibility_threshold_m=int(sen_vis),
            cooldown_minutes=int(sen_cool),
            persist_predictions=True,
        )
    st.session_state["last_sentinel_scan"] = scan_summary

if "last_sentinel_scan" in st.session_state:
    ss = st.session_state["last_sentinel_scan"]
    st.markdown(
        '<div class="fs-kpi-grid">'
        f'<div class="fs-card"><div class="fs-kpi-label">Cities Scanned</div><div class="fs-kpi-value">{ss["cities_scanned"]}</div><div class="fs-kpi-sub">{ss["cities_succeeded"]} succeeded</div></div>'
        f'<div class="fs-card"><div class="fs-kpi-label">Rising Danger</div><div class="fs-kpi-value">{ss["rising_danger_count"]}</div><div class="fs-kpi-sub">Worsening to HIGH/SEV</div></div>'
        f'<div class="fs-card"><div class="fs-kpi-label">Alerts Logged</div><div class="fs-kpi-value">{ss["alerts_triggered"]}</div><div class="fs-kpi-sub">{ss["alerts_deduplicated"]} suppressed dupes</div></div>'
        f'<div class="fs-card"><div class="fs-kpi-label">SNS Confirmed</div><div class="fs-kpi-value">{ss["sns_confirmed_sent"]}</div><div class="fs-kpi-sub">Real email publishes</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "City": r["city"],
                    "Current Risk": r.get("current_risk"),
                    "Peak Future": f"{r.get('peak_future_risk')} ({r.get('peak_future_horizon')})",
                    "Trend": r.get("trend"),
                    "Rising Danger": "YES" if r.get("rising_to_danger") else "No",
                    "Obs Vis (m)": r.get("measured_visibility_m"),
                    "Alert Status": (
                        "Deduplicated" if r.get("alert_deduplicated")
                        else ("SNS Sent" if r.get("sns_delivered") else ("Logged (Demo)" if r.get("alert_triggered") else "Clear"))
                    ),
                }
                for r in ss["results"]
                if r.get("ok")
            ]
        ),
        width="stretch",
        hide_index=True,
    )

st.markdown('<div class="fs-divider"></div>', unsafe_allow_html=True)

col_cfg, col_sub = st.columns([1.25, 1.0])
with col_cfg:
    st.markdown('<div class="fs-section-title">Single-City Check &amp; Test Alert</div>', unsafe_allow_html=True)
    with st.form("alert_eval_form"):
        city = st.selectbox("City to Evaluate", options=list(CITIES.keys()), index=1)
        b1, b2 = st.columns(2)
        with b1:
            eval_btn = st.form_submit_button("Evaluate City", type="primary", width="stretch")
        with b2:
            test_btn = st.form_submit_button("Send Test Alert", width="stretch")

    if eval_btn or test_btn:
        w = get_city_weather(city)
        if not w.get("error"):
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
            outcome = evaluate_and_dispatch_alert(
                prediction=pred,
                visibility_threshold_m=int(sen_vis),
                cooldown_minutes=int(sen_cool),
                force_send=bool(test_btn),
            )
            if outcome.get("deduplicated"):
                st.info(f"**Deduplicated:** {outcome['reason']}")
            elif outcome.get("triggered") and outcome.get("delivered"):
                st.success(f"**SNS Confirmed:** {outcome['reason']}")
            elif outcome.get("triggered"):
                st.warning(f"**Logged (Demo / SNS offline):** {outcome['reason']}")
            else:
                st.success(f"**Clear:** {outcome['reason']}")

with col_sub:
    st.markdown('<div class="fs-section-title">Email Subscription (Amazon SNS)</div>', unsafe_allow_html=True)
    with st.form("sns_subscribe_form"):
        email = st.text_input("Recipient Email Address", placeholder="ops-team@example.com")
        sub_btn = st.form_submit_button("Subscribe to Fog Alerts", width="stretch", disabled=not sns_active)
    if sub_btn and email.strip():
        try:
            sns = SNSService(topic_arn=settings.sns_topic_arn, region=settings.aws_region)
            res = sns.subscribe_email(email.strip())
            st.success(res["note"])
        except Exception as exc:
            st.error(f"SNS subscription failed: {exc}")
    render_story_image("smart_highway_sensors_web.jpg", "Smart expressway gantries consuming automated Sentinel warnings.", max_height_px=155)

st.markdown('<div class="fs-divider"></div>', unsafe_allow_html=True)
alerts = list_alerts(limit=100)
st.markdown('<div class="fs-section-title">Alert History</div>', unsafe_allow_html=True)
if alerts:
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Timestamp (UTC)": str(a.get("timestamp", ""))[:19],
                    "City": a.get("city"),
                    "Severity": a.get("severity"),
                    "Risk": a.get("risk_level"),
                    "Obs Vis (m)": a.get("measured_visibility_m"),
                    "Channel": a.get("delivery_channel"),
                    "SNS Sent": "Yes" if a.get("delivered_via_sns") else "No (Demo)",
                    "Reason": a.get("reason"),
                }
                for a in alerts
            ]
        ),
        width="stretch",
        hide_index=True,
    )
else:
    st.info("No alerts logged yet. Click **Run Sentinel Scan Now** or **Send Test Alert** above.")
