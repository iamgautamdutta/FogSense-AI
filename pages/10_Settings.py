"""Settings & Alert Preferences Page (with Explicit Emergency-Contact Consent)."""

from __future__ import annotations

import json
from pathlib import Path
import streamlit as st

from aws.session import get_connection_status
from config import CITIES, DATA_DIR, MODELS_DIR
from ml.predict import load_saved_metrics
from services.alert_service import (
    dispatch_emergency_contact_alert,
    load_notification_preferences,
    save_notification_preferences,
)
from ui.components import render_hero, render_mode_banner, render_sidebar_brand
from ui.theme import inject_theme

try:
    st.set_page_config(page_title="Settings — FogSense AI", page_icon="F", layout="wide")
except Exception:
    pass

inject_theme()
render_sidebar_brand()

render_hero(
    eyebrow="Preferences, Privacy & Governance",
    title="Settings & Notification Consent",
    subtitle=(
        "Configure alert thresholds, monitored cities, preferred assistant language, "
        "and explicit consent for emergency-contact notifications."
    ),
    bg_image="cloud_architecture_banner_web.jpg",
    pills=["Explicit Consent Gate", "Alert Thresholds", "EN / हिन्दी", "Transparency"],
)

render_mode_banner()

prefs = load_notification_preferences()

with st.form("fogsense_settings_form"):
    c1, c2 = st.columns(2)
    with c1:
        lang = st.selectbox(
            "Preferred Language (AI & Explanations)",
            options=["English", "हिन्दी"],
            index=0 if prefs.get("language") == "English" else 1,
        )
        vis_thr = st.slider(
            "Alert Visibility Threshold (meters)",
            min_value=100,
            max_value=1000,
            value=int(prefs.get("visibility_threshold_m", 500)),
            step=50,
        )
        cooldown = st.slider(
            "Duplicate-Alert Cooldown (minutes)",
            min_value=15,
            max_value=240,
            value=int(prefs.get("alert_cooldown_minutes", 60)),
            step=15,
        )
    with c2:
        monitored = st.multiselect(
            "Monitored North India Cities (Sentinel)",
            options=list(CITIES.keys()),
            default=[c for c in prefs.get("monitored_cities", ["Delhi", "Agra"]) if c in CITIES],
        )
        email_alerts = st.checkbox(
            "Enable Email Fog Alerts (requires AWS SNS setup)",
            value=bool(prefs.get("email_alerts_enabled", False)),
        )

    st.markdown('<div class="fs-divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="fs-section-title">Emergency Contact Notifications (Consent Required)</div>', unsafe_allow_html=True)
    e1, e2 = st.columns(2)
    with e1:
        ec_enabled = st.checkbox(
            "Enable emergency-contact notifications",
            value=bool(prefs.get("emergency_contact_enabled", False)),
        )
        ec_name = st.text_input("Contact Name", value=str(prefs.get("emergency_contact_name", "")))
    with e2:
        ec_channel = st.text_input(
            "Contact Email / Channel (stored locally in Demo Mode)",
            value=str(prefs.get("emergency_contact_channel", "")),
        )
        ec_consent = st.checkbox(
            "I explicitly consent to sending fog-alert messages to this contact when configured.",
            value=bool(prefs.get("emergency_contact_consent_given", False)),
        )

    saved_btn = st.form_submit_button("Save Preferences", type="primary", width="stretch")

if saved_btn:
    updated = save_notification_preferences(
        {
            "language": lang,
            "monitored_cities": monitored or ["Delhi"],
            "visibility_threshold_m": int(vis_thr),
            "alert_cooldown_minutes": int(cooldown),
            "email_alerts_enabled": bool(email_alerts),
            "emergency_contact_enabled": bool(ec_enabled),
            "emergency_contact_name": ec_name.strip(),
            "emergency_contact_channel": ec_channel.strip(),
            "emergency_contact_consent_given": bool(ec_consent),
            "emergency_contact_consent_timestamp": (
                prefs.get("emergency_contact_consent_timestamp") if ec_consent else None
            ),
        }
    )
    prefs = updated
    st.success("Preferences saved.")

if prefs.get("emergency_contact_consent_given") and prefs.get("emergency_contact_consent_timestamp"):
    st.caption(f"Consent recorded (UTC): `{prefs['emergency_contact_consent_timestamp']}`")
else:
    st.caption("Emergency-contact notifications are **blocked** until explicit consent is checked and saved.")

if st.button("Test Emergency Contact Gate"):
    res = dispatch_emergency_contact_alert(
        {"city": (prefs.get("monitored_cities") or ["Delhi"])[0], "risk_level": "SEVERE RISK", "confidence": 0.9}
    )
    if res.get("delivered"):
        st.success(f"Delivered via Amazon SNS: {res['reason']}")
    elif res.get("dispatched"):
        st.info(f"Allowed (consent verified), logged in Demo Mode — status: `{res['delivery_status']}` (SNS not connected).")
    else:
        st.warning(res.get("reason", "Blocked."))

st.markdown('<div class="fs-divider"></div>', unsafe_allow_html=True)
st.markdown('<div class="fs-section-title">System, Dataset & Model Transparency</div>', unsafe_allow_html=True)

aws_status = get_connection_status()
metrics = load_saved_metrics() or {}
meta = metrics.get("metadata", {})
dq_path = DATA_DIR / "dataset_quality_report.json"
vr_path = MODELS_DIR / "visibility_regression_report.json"

s1, s2, s3 = st.columns(3)
with s1:
    st.metric("AWS Status", "CONNECTED" if aws_status.get("aws_credentials_present") else "DEMO MODE")
with s2:
    st.metric("Selected ML Model", str(meta.get("model_name", "unknown")))
with s3:
    st.metric("Dataset Version", str(meta.get("dataset_version", "unknown")))

if dq_path.exists():
    with st.expander("View Dataset Quality Report (dataset_quality_report.json)"):
        st.json(json.loads(dq_path.read_text(encoding="utf-8")))

if vr_path.exists():
    with st.expander("View Separate Visibility Regression Experiment (Estimated, NOT Measured)"):
        st.json(json.loads(vr_path.read_text(encoding="utf-8")))
