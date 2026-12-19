"""Alert Centre — configurable visibility threshold, deduplication, and Amazon SNS alerts."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from aws.sns_service import SNSService
from config import CITIES, get_settings
from ml.predict import predict_fog_risk
from services.alert_service import evaluate_and_dispatch_alert, list_alerts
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
    eyebrow="Amazon SNS · Deduplicated Safety Notifications",
    title="Intelligent Fog Alert Centre",
    subtitle=(
        "Configure visibility alert thresholds, prevent duplicate alert fatigue with smart cooldown windows, "
        "manage email subscriptions, and inspect your full alert history."
    ),
    bg_image="smart_highway_sensors_web.jpg",
    pills=["Amazon SNS Email", "Cooldown Deduplication", "Threshold Override"],
)
render_mode_banner()

settings = get_settings()
sns_active = aws_status["services"]["sns"]["active"]

if not sns_active:
    st.info(
        "**DEMO MODE:** Amazon SNS topic is not configured or AWS credentials are unavailable. "
        "Triggered alerts are recorded locally (`data/local_alerts.json`) to demonstrate deduplication and workflow."
    )

col_cfg, col_sub = st.columns([1.25, 1.0])

with col_cfg:
    st.markdown('<div class="fs-section-title">Alert Rule &amp; Live Evaluation</div>', unsafe_allow_html=True)
    with st.form("alert_eval_form"):
        city = st.selectbox("City to Evaluate", options=list(CITIES.keys()), index=1)
        vis_threshold = st.slider(
            "Visibility Alert Threshold (meters)",
            min_value=100,
            max_value=1500,
            value=int(settings.alert_visibility_threshold_m),
            step=50,
            help="Trigger HIGH alert if measured visibility falls below this value (or CRITICAL below 200 m).",
        )
        cooldown_min = st.slider(
            "Duplicate Suppression Cooldown (minutes)",
            min_value=0,
            max_value=240,
            value=int(settings.alert_cooldown_minutes),
            step=15,
            help="Prevents repeated notifications for the same city + severity state during this window.",
        )
        b1, b2 = st.columns(2)
        with b1:
            eval_btn = st.form_submit_button("Evaluate City & Alert", type="primary", width="stretch")
        with b2:
            test_btn = st.form_submit_button("Send Manual Test Alert", width="stretch")

    if eval_btn or test_btn:
        with st.spinner(f"Evaluating weather & fog risk for {city}..."):
            w = get_city_weather(city)
            if w.get("error"):
                st.error(w["error"])
            else:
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
                    visibility_threshold_m=vis_threshold,
                    cooldown_minutes=cooldown_min,
                    force_send=bool(test_btn),
                )
                if outcome.get("deduplicated"):
                    st.info(f"**Deduplicated:** {outcome['reason']}")
                elif outcome.get("triggered") and outcome.get("delivered"):
                    st.success(f"**Sent via Amazon SNS:** {outcome['reason']}")
                elif outcome.get("triggered"):
                    st.warning(f"**Alert Logged (Demo / SNS offline):** {outcome['reason']}")
                else:
                    st.success(f"**No Alert Needed:** {outcome['reason']}")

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

    if not sns_active:
        st.caption(
            "To enable real email alerts, deploy `infrastructure/template.yaml` and set "
            "`SNS_TOPIC_ARN` plus IAM/AWS credentials in your `.env` or compute IAM role."
        )
    else:
        st.caption(f"Topic ARN: `{settings.sns_topic_arn}`")
        try:
            sns = SNSService(topic_arn=settings.sns_topic_arn, region=settings.aws_region)
            subs = sns.list_subscriptions().get("subscriptions", [])
            if subs:
                st.dataframe(pd.DataFrame(subs), width="stretch", hide_index=True)
        except Exception as exc:
            st.caption(f"Unable to list topic subscriptions: {exc}")

    render_story_image(
        "smart_highway_sensors_web.jpg",
        "Smart highway gantries & roadside sensors powering real-time fog alerts.",
        max_height_px=155,
    )

st.markdown('<div class="fs-divider"></div>', unsafe_allow_html=True)

alerts = list_alerts(limit=100)
crit_count = sum(1 for a in alerts if a.get("severity") == "CRITICAL")
sns_count = sum(1 for a in alerts if a.get("delivered_via_sns"))

st.markdown(
    '<div class="fs-kpi-grid">'
    f'<div class="fs-card"><div class="fs-kpi-label">Total Logged Alerts</div><div class="fs-kpi-value">{len(alerts)}</div><div class="fs-kpi-sub">Deduplicated event log</div></div>'
    f'<div class="fs-card"><div class="fs-kpi-label">Critical Alerts</div><div class="fs-kpi-value">{crit_count}</div><div class="fs-kpi-sub" style="color:#EF4444;">Severe / &lt; 200 m visibility</div></div>'
    f'<div class="fs-card"><div class="fs-kpi-label">Delivered via SNS</div><div class="fs-kpi-value">{sns_count}</div><div class="fs-kpi-sub" style="color:#22C55E;">Live email publishes</div></div>'
    '</div>',
    unsafe_allow_html=True,
)

st.markdown('<div class="fs-section-title">Alert History</div>', unsafe_allow_html=True)

if alerts:
    rows = [
        {
            "Timestamp (UTC)": str(a.get("timestamp", ""))[:19],
            "City": a.get("city"),
            "Severity": a.get("severity"),
            "Predicted Risk": a.get("risk_level"),
            "Measured Vis (m)": a.get("measured_visibility_m"),
            "Channel": a.get("delivery_channel"),
            "SNS Msg ID": a.get("sns_message_id") or "—",
            "Reason": a.get("reason"),
        }
        for a in alerts
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
else:
    st.info("No alerts recorded yet. Click **Evaluate City & Alert** or **Send Manual Test Alert** above to test deduplication.")
