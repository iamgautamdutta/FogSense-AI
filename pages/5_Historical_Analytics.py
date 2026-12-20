"""Historical Analytics, 6-Model Benchmark Comparison, SHAP & Data Drift Monitoring."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import CITIES, RISK_COLORS
from ml.benchmark import load_benchmark_report
from ml.predict import load_saved_metrics
from services.history_service import get_history_storage_label, list_predictions
from services.monitoring_service import compute_monitoring_report
from services.weather_service import get_city_weather
from ui.charts import (
    make_city_risk_chart,
    make_confusion_matrix_figure,
    make_feature_importance_figure,
    make_history_trend_chart,
    make_model_comparison_chart,
    make_safety_recall_chart,
)
from ui.components import render_hero, render_mode_banner, render_sidebar_brand, render_story_image
from ui.theme import inject_theme

try:
    st.set_page_config(page_title="Historical Analytics — FogSense AI", page_icon="F", layout="wide")
except Exception:
    pass

inject_theme()
render_sidebar_brand()

render_hero(
    eyebrow="Analytics · ML Benchmarking · Monitoring",
    title="Analytics & Model Intelligence",
    subtitle=(
        "Explore DynamoDB prediction history, compare 6 benchmarked ML algorithms, inspect explainability, "
        "and monitor data freshness and distribution shifts."
    ),
    bg_image="cloud_architecture_banner_web.jpg",
    pills=["6-Model Benchmark", "SHAP & Safety Metrics", "Drift Monitoring"],
)
render_mode_banner()

storage_label = get_history_storage_label()
st.caption(f"Active Persistence Backend: **{storage_label}**")

tab_hist, tab_bench, tab_eval, tab_mon = st.tabs(
    ["Prediction History", "6-Model Benchmark", "Selected Model & SHAP", "Data & Drift Monitoring"]
)

with tab_hist:
    f1, f2 = st.columns([1.8, 1.0])
    with f1:
        city_filter = st.selectbox("Filter by City", options=["All Cities"] + list(CITIES.keys()))
    with f2:
        limit = st.slider("Max Records", min_value=20, max_value=300, value=120, step=20)

    records = list_predictions(city=city_filter if city_filter != "All Cities" else None, limit=limit)
    df = pd.DataFrame(records)

    if df.empty:
        st.info("No prediction records found for this filter. Run a prediction or Sentinel scan first.")
    else:
        total = len(df)
        high_sev = int(df["risk_level"].isin(["HIGH RISK", "SEVERE RISK"]).sum())
        avg_conf = float(df["confidence"].mean()) * 100.0 if "confidence" in df.columns else 0.0
        top_city = (
            df[df["risk_level"].isin(["HIGH RISK", "SEVERE RISK"])]["city"].value_counts().index[0]
            if high_sev > 0
            else "None"
        )

        st.markdown(
            '<div class="fs-kpi-grid">'
            f'<div class="fs-card"><div class="fs-kpi-label">Total Predictions</div><div class="fs-kpi-value">{total}</div><div class="fs-kpi-sub">{storage_label.split(" (")[0]}</div></div>'
            f'<div class="fs-card"><div class="fs-kpi-label">High / Severe Events</div><div class="fs-kpi-value">{high_sev}</div><div class="fs-kpi-sub" style="color:{RISK_COLORS["HIGH RISK"]};">{high_sev/total*100:.1f}% of records</div></div>'
            f'<div class="fs-card"><div class="fs-kpi-label">Avg Confidence</div><div class="fs-kpi-value">{avg_conf:.1f}%</div><div class="fs-kpi-sub">Selected model proba</div></div>'
            f'<div class="fs-card"><div class="fs-kpi-label">Most Affected City</div><div class="fs-kpi-value">{top_city}</div><div class="fs-kpi-sub" style="color:{RISK_COLORS["SEVERE RISK"]};">Highest elevated count</div></div>'
            '</div>',
            unsafe_allow_html=True,
        )

        st.plotly_chart(make_history_trend_chart(df), width="stretch", theme=None)
        st.plotly_chart(make_city_risk_chart(df), width="stretch", theme=None)

        if "inputs" in df.columns:
            flat_rows = []
            for rec in records:
                inp = rec.get("inputs") or {}
                flat_rows.append(
                    {
                        "Timestamp (UTC)": str(rec.get("timestamp", ""))[:19],
                        "City": rec.get("city"),
                        "Risk Level": rec.get("risk_level"),
                        "Confidence (%)": round(float(rec.get("confidence", 0.0)) * 100.0, 1),
                        "Temp (°C)": inp.get("temperature_c"),
                        "RH (%)": inp.get("humidity_pct"),
                        "Wind (km/h)": inp.get("wind_speed_kmh"),
                        "Obs Vis (m)": rec.get("measured_visibility_m"),
                        "Model": rec.get("model_version", ""),
                        "Source": rec.get("data_source", ""),
                    }
                )
            table_df = pd.DataFrame(flat_rows)
            st.dataframe(table_df, width="stretch", hide_index=True)
            st.download_button(
                "Download History CSV",
                data=table_df.to_csv(index=False).encode("utf-8"),
                file_name="fogsense_prediction_history.csv",
                mime="text/csv",
            )

with tab_bench:
    bench = load_benchmark_report()
    if not bench:
        st.info("Benchmark report not found. Run `python -m ml.benchmark` to compare all 6 models.")
    else:
        st.success(f"**Auto-Selected Winner:** **{bench['selected_model']}** (`{bench['selected_version']}`) — {bench['selection_rationale']}")
        st.warning(
            "**Dataset Transparency:** All benchmark metrics below are evaluated on **synthetic physics-based data** "
            f"(`{bench['data_sources']}`, `train={bench['train_samples']}`, `test={bench['test_samples']}`) — "
            "NOT field-validated real-world forecast accuracy."
        )

        lb = bench["leaderboard"]
        lb_df = pd.DataFrame(
            [
                {
                    "Rank": i + 1,
                    "Model": r["model_name"],
                    "Safety Score": r["selection_score"],
                    "Accuracy": r["accuracy"],
                    "Macro F1": r["macro_f1"],
                    "Weighted F1": r["weighted_f1"],
                    "HIGH Recall": r["high_recall"],
                    "SEVERE Recall": r["severe_recall"],
                    "Dangerous FNR": r["dangerous_fnr"],
                    "5-Fold CV F1": f"{r['cv_5fold_macro_f1_mean']:.4f} ± {r['cv_5fold_macro_f1_std']:.3f}",
                    "Temporal F1": r.get("temporal_macro_f1"),
                    "Train (ms)": r["train_time_ms"],
                    "Infer/row (ms)": r["inference_per_sample_ms"],
                }
                for i, r in enumerate(lb)
            ]
        )
        st.dataframe(lb_df, width="stretch", hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(make_model_comparison_chart(lb, "macro_f1", "Macro F1 Comparison (Green = Selected)"), width="stretch", theme=None)
        with c2:
            st.plotly_chart(make_model_comparison_chart(lb, "accuracy", "Accuracy Comparison (Green = Selected)"), width="stretch", theme=None)

        st.plotly_chart(make_safety_recall_chart(lb), width="stretch", theme=None)
        c3, c4 = st.columns(2)
        with c3:
            st.plotly_chart(make_model_comparison_chart(lb, "train_time_ms", "Training Time (ms)"), width="stretch", theme=None)
        with c4:
            st.plotly_chart(make_model_comparison_chart(lb, "inference_per_sample_ms", "Inference Latency / Row (ms)"), width="stretch", theme=None)

        with st.expander("View Documented Selection Weights"):
            st.json(bench.get("selection_weights", {}))

with tab_eval:
    metrics = load_saved_metrics()
    if not metrics:
        st.error("Model metrics not found. Run `python -m ml.benchmark`.")
    else:
        meta = metrics.get("metadata", {})
        st.warning(
            f"**Active Model:** `{meta.get('model_name', 'Unknown')}` (`{meta.get('model_version')}`). "
            "Visibility is strictly excluded from model features (`leakage_audit_passed=True`). "
            "Metrics reflect synthetic data until validated against real-world station observations."
        )

        st.markdown(
            '<div class="fs-kpi-grid">'
            f'<div class="fs-card"><div class="fs-kpi-label">Test Accuracy</div><div class="fs-kpi-value">{metrics["accuracy"]*100:.1f}%</div><div class="fs-kpi-sub">{metrics["test_samples"]} held-out rows</div></div>'
            f'<div class="fs-card"><div class="fs-kpi-label">Macro F1</div><div class="fs-kpi-value">{metrics["macro_f1"]:.3f}</div><div class="fs-kpi-sub">CV-5: {metrics["cv_5fold_macro_f1_mean"]:.3f} ± {metrics["cv_5fold_macro_f1_std"]:.3f}</div></div>'
            f'<div class="fs-card"><div class="fs-kpi-label">HIGH / SEVERE Recall</div><div class="fs-kpi-value">{metrics.get("high_severe_recall_avg", 0)*100:.1f}%</div><div class="fs-kpi-sub">FNR: {metrics.get("dangerous_fnr", 0)*100:.1f}%</div></div>'
            f'<div class="fs-card"><div class="fs-kpi-label">Within-1-Tier</div><div class="fs-kpi-value">{metrics["within_one_tier_accuracy"]*100:.1f}%</div><div class="fs-kpi-sub">Log Loss: {metrics.get("log_loss", 0):.3f}</div></div>'
            '</div>',
            unsafe_allow_html=True,
        )

        st.plotly_chart(make_confusion_matrix_figure(metrics["confusion_matrix"], metrics["class_labels"]), width="stretch", theme=None)

        if metrics.get("feature_importances"):
            st.plotly_chart(make_feature_importance_figure(metrics["feature_importances"]), width="stretch", theme=None)
        else:
            st.info(
                f"`{meta.get('model_name')}` (RBF kernel SVM) does not expose native linear/Gini feature weights. "
                "Local prediction explanations automatically use our median-perturbation sensitivity method; "
                "for `shap.TreeExplainer` global importances, inspect the tree models (Random Forest / XGBoost)."
            )

        pc_rows = [
            {"Risk Class": cls, "Precision": vals["precision"], "Recall": vals["recall"], "F1 Score": vals["f1_score"], "Support": vals["support"]}
            for cls, vals in metrics.get("per_class", {}).items()
        ]
        st.dataframe(pd.DataFrame(pc_rows), width="stretch", hide_index=True)
        render_story_image("ml_fog_science_web.jpg", "Dew point depression, humidity, and calm winds drive fog risk.", max_height_px=200)

        with st.expander("Full Metadata & Leakage Audit"):
            st.json(meta)

with tab_mon:
    if st.button("Check Live Weather Freshness Now", type="primary"):
        snaps = [get_city_weather(c) for c in ["Delhi", "Agra", "Chandigarh"]]
        st.session_state["mon_snaps"] = snaps
    mon = compute_monitoring_report(weather_snapshots=st.session_state.get("mon_snaps"))

    st.markdown(
        '<div class="fs-kpi-grid">'
        f'<div class="fs-card"><div class="fs-kpi-label">Weather API Status</div><div class="fs-kpi-value" style="font-size:1.15rem;">{mon["weather_api_status"]}</div><div class="fs-kpi-sub">Live: {mon["live_weather_cities"]} · Demo: {mon["demo_weather_cities"]}</div></div>'
        f'<div class="fs-card"><div class="fs-kpi-label">Last Prediction Age</div><div class="fs-kpi-value">{mon["last_prediction_age_min"] if mon["last_prediction_age_min"] is not None else "N/A"} m</div><div class="fs-kpi-sub">{mon["prediction_records_checked"]} records checked</div></div>'
        f'<div class="fs-card"><div class="fs-kpi-label">Missing Visibility</div><div class="fs-kpi-value">{mon["missing_visibility_pct"]}%</div><div class="fs-kpi-sub">In stored prediction log</div></div>'
        f'<div class="fs-card"><div class="fs-kpi-label">Active Model</div><div class="fs-kpi-value" style="font-size:1.05rem; white-space:normal;">{mon["model_name"]}</div><div class="fs-kpi-sub">{mon["model_version"]}</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.info(mon["honest_caveat"])
    if mon["drift_rows"]:
        st.markdown('<div class="fs-section-title">Weather Feature Distribution Shift Check</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(mon["drift_rows"]), width="stretch", hide_index=True)
    else:
        st.info("Not enough recent prediction records yet to compute distribution shift.")
