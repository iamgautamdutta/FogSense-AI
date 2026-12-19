"""Historical Analytics & ML Model Evaluation page backed by DynamoDB / Local Demo store."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import CITIES, RISK_COLORS
from ml.predict import load_saved_metrics
from services.history_service import get_history_storage_label, list_predictions
from ui.charts import (
    make_city_risk_chart,
    make_confusion_matrix_figure,
    make_feature_importance_figure,
    make_history_trend_chart,
)
from ui.components import render_hero, render_mode_banner, render_sidebar_brand
from ui.theme import inject_theme

try:
    st.set_page_config(page_title="Historical Analytics — FogSense AI", page_icon="F", layout="wide")
except Exception:
    pass

inject_theme()
render_sidebar_brand()

render_hero(
    eyebrow="Amazon DynamoDB · Analytics & Model Governance",
    title="Historical Fog Analytics",
    subtitle=(
        "Explore daily and weekly prediction trends, identify recurring fog hotspots, "
        "and inspect real held-out evaluation metrics for our anti-leakage Random Forest model."
    ),
    bg_image="cloud_architecture_banner_web.jpg",
    pills=["DynamoDB Persistence", "CSV Export", "Transparent Model Evaluation"],
)
render_mode_banner()

storage_label = get_history_storage_label()
st.caption(f"Active Persistence Backend: **{storage_label}**")

tab_hist, tab_eval = st.tabs(["Prediction History & Trends", "ML Model Evaluation (Anti-Leakage)"])

with tab_hist:
    f1, f2 = st.columns([1.8, 1.0])
    with f1:
        city_filter = st.selectbox("Filter by City", options=["All Cities"] + list(CITIES.keys()))
    with f2:
        limit = st.slider("Max Records", min_value=20, max_value=300, value=120, step=20)

    records = list_predictions(city=city_filter if city_filter != "All Cities" else None, limit=limit)
    df = pd.DataFrame(records)

    if df.empty:
        st.info("No prediction records found for this filter. Run a prediction on the Fog Prediction page.")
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
            f'<div class="fs-card"><div class="fs-kpi-label">Avg Confidence</div><div class="fs-kpi-value">{avg_conf:.1f}%</div><div class="fs-kpi-sub">Random Forest proba</div></div>'
            f'<div class="fs-card"><div class="fs-kpi-label">Most Affected City</div><div class="fs-kpi-value">{top_city}</div><div class="fs-kpi-sub" style="color:{RISK_COLORS["SEVERE RISK"]};">Highest elevated count</div></div>'
            '</div>',
            unsafe_allow_html=True,
        )

        st.plotly_chart(make_history_trend_chart(df), width="stretch")
        st.plotly_chart(make_city_risk_chart(df), width="stretch")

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
                        "Dew Pt (°C)": inp.get("dew_point_c"),
                        "RH (%)": inp.get("humidity_pct"),
                        "Wind (km/h)": inp.get("wind_speed_kmh"),
                        "Pressure (hPa)": inp.get("pressure_hpa"),
                        "Obs Vis (m)": rec.get("measured_visibility_m"),
                        "Source": rec.get("data_source", ""),
                        "Backend": rec.get("inference_backend", ""),
                    }
                )
            table_df = pd.DataFrame(flat_rows)
            st.markdown('<div class="fs-section-title">Prediction Log</div>', unsafe_allow_html=True)
            st.dataframe(table_df, width="stretch", hide_index=True)

            csv_bytes = table_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download History CSV",
                data=csv_bytes,
                file_name="fogsense_prediction_history.csv",
                mime="text/csv",
            )

with tab_eval:
    metrics = load_saved_metrics()
    if not metrics:
        st.error("Model metrics not found. Run `python -m ml.train_model` to train and evaluate the model.")
    else:
        meta = metrics.get("metadata", {})
        st.warning(
            "**Honest Evaluation Notice:** Metrics below come directly from evaluating the Random Forest model "
            f"on a held-out split of `{meta.get('dataset_path')}` (`data_sources={meta.get('data_sources')}`). "
            "They are **not** claims of field-validated meteorological accuracy. Visibility is strictly excluded "
            "from all model features to prevent target leakage."
        )

        lr_f1 = metrics.get("baseline_logistic_regression", {}).get("macro_f1", 0.0)
        st.markdown(
            '<div class="fs-kpi-grid">'
            f'<div class="fs-card"><div class="fs-kpi-label">Test Accuracy</div><div class="fs-kpi-value">{metrics["accuracy"]*100:.1f}%</div><div class="fs-kpi-sub">{metrics["test_samples"]} held-out rows</div></div>'
            f'<div class="fs-card"><div class="fs-kpi-label">Macro F1</div><div class="fs-kpi-value">{metrics["macro_f1"]:.3f}</div><div class="fs-kpi-sub">CV-5: {metrics["cv_5fold_macro_f1_mean"]:.3f} ± {metrics["cv_5fold_macro_f1_std"]:.3f}</div></div>'
            f'<div class="fs-card"><div class="fs-kpi-label">Within-1-Tier Acc</div><div class="fs-kpi-value">{metrics["within_one_tier_accuracy"]*100:.1f}%</div><div class="fs-kpi-sub" style="color:#86EFAC;">Ordinal closeness</div></div>'
            f'<div class="fs-card"><div class="fs-kpi-label">Baseline LR Macro F1</div><div class="fs-kpi-value">{lr_f1:.3f}</div><div class="fs-kpi-sub">RF vs LR: {(metrics["macro_f1"]-lr_f1):+.3f}</div></div>'
            '</div>',
            unsafe_allow_html=True,
        )

        st.plotly_chart(
            make_confusion_matrix_figure(metrics["confusion_matrix"], metrics["class_labels"]),
            width="stretch",
        )
        st.plotly_chart(
            make_feature_importance_figure(metrics.get("feature_importances", [])),
            width="stretch",
        )
        from ui.components import render_story_image

        render_story_image(
            "ml_fog_science_web.jpg",
            "Dew point depression, humidity, and wind stagnation dominate the Random Forest importance ranking.",
            max_height_px=210,
        )

        st.markdown('<div class="fs-section-title">Per-Class Classification Report</div>', unsafe_allow_html=True)
        pc_rows = [
            {
                "Risk Class": cls,
                "Precision": vals["precision"],
                "Recall": vals["recall"],
                "F1 Score": vals["f1_score"],
                "Support": vals["support"],
            }
            for cls, vals in metrics.get("per_class", {}).items()
        ]
        st.dataframe(pd.DataFrame(pc_rows), width="stretch", hide_index=True)

        with st.expander("Leakage Audit & Training Metadata"):
            st.json(meta)
