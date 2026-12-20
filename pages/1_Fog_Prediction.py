"""Fog Prediction page — ML inference, one-click demo presets, & What-If sensitivity simulator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from config import CITIES
from ml.predict import predict_fog_risk
from ml.preprocessing import compute_dew_point_c
from services.alert_service import evaluate_and_dispatch_alert
from services.api_client import APIGatewayClient
from services.forecast_service import forecast_fog_horizons
from services.history_service import save_prediction
from services.weather_service import get_city_weather
from ui.charts import (
    make_multi_horizon_forecast_chart,
    make_probability_bar_chart,
    make_risk_gauge,
    make_sensitivity_curve_chart,
)
from ui.components import (
    render_factor_explanations,
    render_hero,
    render_mode_banner,
    render_risk_panel,
    render_sidebar_brand,
    render_story_image,
)
from ui.theme import inject_theme

try:
    st.set_page_config(page_title="Fog Prediction — FogSense AI", page_icon="F", layout="wide")
except Exception:
    pass

inject_theme()
render_sidebar_brand()

render_hero(
    eyebrow="Machine Learning · Multi-Model Auto-Selection",
    title="AI Fog Severity Prediction",
    subtitle=(
        "Test real weather observations, run one-click winter scenarios, explore live What-If "
        "sensitivity curves, and forecast up to +12 hours. Measured visibility is strictly excluded."
    ),
    bg_image="ml_fog_science_web.jpg",
    pills=["6-Model Benchmark", "Zero Visibility Leakage", "SHAP + Multi-Horizon"],
)
render_mode_banner()

# One-click realistic winter scenario presets (awesome for live hackathon demos!)
SCENARIOS = {
    "Dense Inversion (Agra 5 AM)": {"city": "Agra", "temperature_c": 6.8, "humidity_pct": 97.0, "wind_speed_kmh": 1.4, "pressure_hpa": 1020.5, "hour_of_day": 5, "month": 1, "measured_vis_m": 120},
    "Cold Wave (Amritsar 6 AM)": {"city": "Amritsar", "temperature_c": 5.2, "humidity_pct": 93.0, "wind_speed_kmh": 2.6, "pressure_hpa": 1019.8, "hour_of_day": 6, "month": 1, "measured_vis_m": 240},
    "Patchy Mist (Lucknow 8 PM)": {"city": "Lucknow", "temperature_c": 12.6, "humidity_pct": 83.0, "wind_speed_kmh": 5.4, "pressure_hpa": 1017.2, "hour_of_day": 20, "month": 12, "measured_vis_m": 780},
    "Clear Day (Jaipur 2 PM)": {"city": "Jaipur", "temperature_c": 22.4, "humidity_pct": 40.0, "wind_speed_kmh": 14.0, "pressure_hpa": 1013.5, "hour_of_day": 14, "month": 2, "measured_vis_m": 8500},
}

if "pred_defaults" not in st.session_state:
    st.session_state.pred_defaults = {
        "temperature_c": 9.2,
        "humidity_pct": 91.0,
        "dew_point_c": 7.8,
        "wind_speed_kmh": 3.4,
        "pressure_hpa": 1018.8,
        "hour_of_day": 6,
        "month": 1,
        "measured_vis_m": 320,
        "city": "Delhi",
    }

st.markdown('<div class="fs-section-title">One-Click Demo Scenarios</div>', unsafe_allow_html=True)
sc_cols = st.columns(2)
for idx, (label, vals) in enumerate(SCENARIOS.items()):
    with sc_cols[idx % 2]:
        if st.button(label, key=f"sc_{idx}", width="stretch"):
            st.session_state.pred_defaults = {
                **vals,
                "dew_point_c": compute_dew_point_c(vals["temperature_c"], vals["humidity_pct"]),
            }
            st.session_state.pred_city = vals["city"]
            st.session_state.force_rerun_pred = True

auto_c1, auto_c2 = st.columns([2.1, 1.1])
with auto_c1:
    city = st.selectbox("Select Location", options=list(CITIES.keys()), index=0, key="pred_city")
with auto_c2:
    st.markdown("<div style='height:1.72rem'></div>", unsafe_allow_html=True)
    load_live = st.button("Load Live Data", width="stretch")

if load_live:
    with st.spinner(f"Loading weather observations for {city}..."):
        w = get_city_weather(city)
    if not w.get("error"):
        st.session_state.pred_defaults = {
            "city": city,
            "temperature_c": float(w["temperature_c"]),
            "humidity_pct": float(w["humidity_pct"]),
            "dew_point_c": float(w["dew_point_c"]),
            "wind_speed_kmh": float(w["wind_speed_kmh"]),
            "pressure_hpa": float(w["pressure_hpa"]),
            "hour_of_day": int(w.get("hour_of_day", 6)),
            "month": int(w.get("month", 1)),
            "measured_vis_m": int(w["visibility_m"]) if w.get("visibility_m") is not None else 0,
        }
        st.session_state.force_rerun_pred = True
        st.success(f"Loaded inputs from: {w.get('source_label')}")

d = st.session_state.pred_defaults

st.info(
    "**Anti-Leakage Separation:** Only meteorological drivers (temperature, dew point, humidity, wind, "
    "pressure, hour, month) enter the Random Forest classifier. Any **Measured Visibility** you enter below "
    "is used solely for side-by-side comparison and safety-threshold alerting."
)

col_form, col_result = st.columns([1.0, 1.28])

with col_form:
    st.markdown('<div class="fs-section-title">Weather Input Parameters</div>', unsafe_allow_html=True)
    with st.form("fog_prediction_form"):
        temp_c = st.slider("Temperature (°C)", min_value=0.0, max_value=30.0, value=float(d["temperature_c"]), step=0.2)
        humidity = st.slider("Relative Humidity (%)", min_value=15.0, max_value=100.0, value=float(d["humidity_pct"]), step=1.0)
        auto_dew = st.checkbox("Auto-compute Dew Point (Magnus formula)", value=True)
        dew_default = min(float(d["dew_point_c"]), temp_c)
        dew_c = st.slider("Dew Point (°C)", min_value=-5.0, max_value=28.0, value=dew_default, step=0.2, disabled=auto_dew)
        wind = st.slider("Wind Speed (km/h)", min_value=0.0, max_value=35.0, value=float(d["wind_speed_kmh"]), step=0.2)
        pressure = st.slider("Atmospheric Pressure (hPa)", min_value=995.0, max_value=1035.0, value=float(d["pressure_hpa"]), step=0.5)
        t1, t2 = st.columns(2)
        with t1:
            hour = st.slider("Time of Day (Hour IST)", min_value=0, max_value=23, value=int(d["hour_of_day"]))
        with t2:
            month = st.selectbox(
                "Winter Month",
                options=[11, 12, 1, 2],
                index=[11, 12, 1, 2].index(d["month"]) if d["month"] in [11, 12, 1, 2] else 2,
                format_func=lambda m: {11: "November", 12: "December", 1: "January", 2: "February"}[m],
            )

        st.markdown('<div class="fs-divider" style="margin:0.75rem 0;"></div>', unsafe_allow_html=True)
        include_obs_vis = st.checkbox("Compare with Observed Measured Visibility (NOT fed to ML)", value=False)
        obs_vis_m = st.number_input(
            "Measured Visibility (meters)",
            min_value=20,
            max_value=15000,
            value=int(d["measured_vis_m"]) if d["measured_vis_m"] > 0 else 400,
            step=50,
            disabled=not include_obs_vis,
        )

        o1, o2 = st.columns(2)
        with o1:
            persist_record = st.checkbox("Save History", value=True)
        with o2:
            check_alert = st.checkbox("Check Alerts", value=True)

        submitted = st.form_submit_button("Predict Fog Risk", type="primary", width="stretch")

effective_dew = compute_dew_point_c(temp_c, humidity) if auto_dew else min(dew_c, temp_c)

payload = {
    "temperature_c": temp_c,
    "dew_point_c": effective_dew,
    "humidity_pct": humidity,
    "wind_speed_kmh": wind,
    "pressure_hpa": pressure,
    "hour_of_day": hour,
    "month": month,
}
measured_vis = float(obs_vis_m) if include_obs_vis else None
should_run = submitted or st.session_state.pop("force_rerun_pred", False) or "last_prediction" not in st.session_state

if should_run:
    api = APIGatewayClient()
    alert_res = None
    with st.spinner("Running selected ML fog severity prediction..."):
        if api.enabled and submitted:
            try:
                api_resp = api.predict(
                    weather_input=payload,
                    city=city,
                    measured_visibility_m=measured_vis,
                    persist=persist_record,
                    evaluate_alert=check_alert,
                )
                pred = api_resp["prediction"]
                alert_res = api_resp.get("alert")
            except Exception as exc:
                st.warning(f"API Gateway unreachable ({exc}); running local inference fallback.")
                pred = predict_fog_risk(payload, city=city, measured_visibility_m=measured_vis)
                if persist_record:
                    save_prediction({**pred, "data_source": "manual_form"})
                if check_alert:
                    alert_res = evaluate_and_dispatch_alert(pred)
        else:
            pred = predict_fog_risk(payload, city=city, measured_visibility_m=measured_vis)
            if submitted:
                if persist_record:
                    saved = save_prediction({**pred, "data_source": "manual_form"})
                    pred["storage_backend"] = saved.get("storage_backend")
                if check_alert:
                    alert_res = evaluate_and_dispatch_alert(pred)

    st.session_state.last_prediction = pred
    st.session_state.last_alert_outcome = alert_res

pred = st.session_state.last_prediction
alert_res = st.session_state.get("last_alert_outcome")

with col_result:
    st.markdown('<div class="fs-section-title">Prediction Output</div>', unsafe_allow_html=True)
    render_risk_panel(pred)

    if alert_res and alert_res.get("triggered"):
        if alert_res.get("deduplicated"):
            st.info(f"Deduplication active: {alert_res['reason']}")
        elif alert_res.get("delivered"):
            st.warning(f"Amazon SNS alert dispatched: {alert_res['reason']}")
        else:
            st.warning(f"Alert logged locally (SNS not connected): {alert_res['reason']}")
    elif submitted and check_alert and alert_res:
        st.success("Below alert threshold — no notification required.")

    st.markdown('<div class="fs-section-title" style="margin-top:0.8rem;">Why the Model Made This Prediction</div>', unsafe_allow_html=True)
    if pred.get("selected_model_name") or pred.get("explanation_method"):
        st.caption(
            f"Active model: **`{pred.get('selected_model_name', 'selected_model')}`** (`{pred.get('model_version', '')}`) · "
            f"Explainer: **`{pred.get('explanation_method', 'local_sensitivity')}`**"
        )
    if pred.get("explanation_narrative"):
        st.info(pred["explanation_narrative"])
    if pred.get("explanation_narrative_hi"):
        st.caption(f"**हिंदी सारांश:** {pred['explanation_narrative_hi']}")
    render_factor_explanations(pred.get("factor_explanations", []))
    if pred.get("explanation_disclaimer"):
        st.caption(pred["explanation_disclaimer"])

    with st.expander("Inspect Engineered Feature Vector (No Visibility Included)"):
        st.json(pred.get("engineered_features", {}))

st.markdown('<div class="fs-divider"></div>', unsafe_allow_html=True)
c1, c2 = st.columns([1.0, 1.25])
with c1:
    st.plotly_chart(make_risk_gauge(pred["risk_level"], pred["confidence"]), width="stretch")
with c2:
    st.plotly_chart(make_probability_bar_chart(pred["probabilities"]), width="stretch")

# Multi-Horizon Fog Forecast (Current, +1h, +3h, +6h, +12h, +24h)
st.markdown('<div class="fs-divider"></div>', unsafe_allow_html=True)
st.markdown('<div class="fs-section-title">Multi-Horizon Fog Forecast (Current → +24 Hours)</div>', unsafe_allow_html=True)
with st.spinner(f"Computing multi-horizon forecast for {city}..."):
    fc = forecast_fog_horizons(city, horizons=[0, 1, 3, 6, 12, 24])
if not fc.get("error") and not fc["forecast_df"].empty:
    st.plotly_chart(make_multi_horizon_forecast_chart(fc["forecast_df"], fc["city"]), width="stretch", theme=None)
    st.caption(
        f"Source: **{fc['source_label']}** · Observed at `{fc.get('observed_at')}` · "
        f"Trend: **`{fc['trend']}`** · Peak future: **`{fc.get('peak_future_risk')}`** ({fc.get('peak_future_horizon')}). "
        f"*{fc['model_note']}*"
    )
else:
    st.warning("Hourly forecast data unavailable for this location.")

# Interactive What-If Sensitivity Simulator
st.markdown('<div class="fs-divider"></div>', unsafe_allow_html=True)
st.markdown('<div class="fs-section-title">What-If Fog Sensitivity Simulator</div>', unsafe_allow_html=True)
sweep_choice = st.radio(
    "Sweep Variable (holds all other inputs fixed at current slider values)",
    options=["Relative Humidity (%)", "Wind Speed (km/h)"],
    horizontal=True,
)
sweep_rows = []
if sweep_choice == "Relative Humidity (%)":
    for rh_val in np.linspace(35, 100, 14):
        test_in = {**payload, "humidity_pct": float(rh_val), "dew_point_c": compute_dew_point_c(temp_c, float(rh_val))}
        pr = predict_fog_risk(test_in, city=city, use_sagemaker_if_available=False)
        sweep_rows.append(
            {
                "val": round(float(rh_val), 1),
                "elevated_prob_pct": round((pr["probabilities"]["HIGH RISK"] + pr["probabilities"]["SEVERE RISK"]) * 100.0, 1),
                "low_prob_pct": round(pr["probabilities"]["LOW RISK"] * 100.0, 1),
            }
        )
else:
    for w_val in np.linspace(0.5, 24.0, 14):
        test_in = {**payload, "wind_speed_kmh": float(w_val)}
        pr = predict_fog_risk(test_in, city=city, use_sagemaker_if_available=False)
        sweep_rows.append(
            {
                "val": round(float(w_val), 1),
                "elevated_prob_pct": round((pr["probabilities"]["HIGH RISK"] + pr["probabilities"]["SEVERE RISK"]) * 100.0, 1),
                "low_prob_pct": round(pr["probabilities"]["LOW RISK"] * 100.0, 1),
            }
        )

st.plotly_chart(make_sensitivity_curve_chart(pd.DataFrame(sweep_rows), "val", sweep_choice), width="stretch")
render_story_image(
    "ml_fog_science_web.jpg",
    "Condensation physics: narrower temperature–dew point spread and calm surface winds drive fog formation.",
    max_height_px=210,
)
