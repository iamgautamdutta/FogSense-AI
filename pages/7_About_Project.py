"""About Project — Hackathon Presentation, AWS Architecture, Cost & Judge Demo Workflow."""

from __future__ import annotations

import html
import pandas as pd
import streamlit as st

from aws.session import get_aws_status
from ml.predict import load_saved_metrics
from ui.components import render_hero, render_mode_banner, render_sidebar_brand, render_story_image
from ui.theme import inject_theme

try:
    st.set_page_config(page_title="About Project — FogSense AI", page_icon="F", layout="wide")
except Exception:
    pass

inject_theme()
aws_status = render_sidebar_brand()

render_hero(
    eyebrow="AWS Winter Hackathon · Architecture & Impact",
    title="About FogSense AI",
    subtitle=(
        "Problem statement, anti-leakage ML rigor, genuine AWS serverless architecture, "
        "Well-Architected cost estimate, and a 3-minute live judge demo script."
    ),
    bg_image="cloud_architecture_banner_web.jpg",
    pills=["7 AWS Integrations", "SAM IaC Template", "Well-Architected Costing"],
)
render_mode_banner()

c1, c2 = st.columns(2)
with c1:
    st.markdown("### 1. Problem Statement")
    st.write(
        "Every winter (November–February), radiative cooling, high relative humidity, calm surface winds, "
        "and boundary-layer trapping produce dense fog across North India's Indo-Gangetic Plain "
        "(Delhi NCR, Agra, Chandigarh, Amritsar, Lucknow, Kanpur). Visibility can plunge below 50–200 m on "
        "expressways like the Yamuna Expressway and NH-44, creating severe disruption and road-safety hazards "
        "for millions of daily commuters and freight operators."
    )
    st.markdown("### 2. Proposed Solution")
    st.write(
        "**FogSense AI** combines a leakage-free Random Forest classifier, live Open-Meteo weather feeds, "
        "a **24-hour Smart Route Planner**, interactive corridor risk mapping, a bilingual **Amazon Bedrock** "
        "safety copilot (English & हिंदी), **Amazon DynamoDB** history, and deduplicated **Amazon SNS** alerts."
    )

with c2:
    st.markdown("### 3. Real-World Applications")
    st.markdown(
        """
        - **Daily Commuters & Families:** Pre-trip corridor timing and best 3-hour departure windows.
        - **Transport & Logistics Fleets:** Dynamic dispatch buffers across NH-44, NH-48, and Agra–Lucknow Expressway.
        - **Highway & Traffic Authorities:** Automated visibility and risk threshold alerts via SNS.
        - **Operations Teams:** Historical DynamoDB analytics identifying chronic winter fog hotspots.
        """
    )
    st.markdown("### 4. Anti-Leakage ML Design")
    metrics = load_saved_metrics()
    if metrics:
        st.success(
            f"**RandomForestClassifier** trained on `{metrics['metadata']['total_samples']}` rows "
            f"(`{', '.join(metrics['metadata']['data_sources'])}`). "
            f"Held-out accuracy: **{metrics['accuracy']*100:.1f}%**, Macro F1: **{metrics['macro_f1']:.3f}**, "
            f"Within-1-Tier: **{metrics['within_one_tier_accuracy']*100:.1f}%**. "
            "Measured visibility is **excluded** from model features to prevent target leakage."
        )

st.markdown('<div class="fs-divider"></div>', unsafe_allow_html=True)

st.markdown("### 5. AWS Cloud Architecture")
v1, v2 = st.columns(2)
with v1:
    render_story_image(
        "cloud_architecture_banner_web.jpg",
        "Serverless telemetry flowing into S3, Lambda, DynamoDB, Bedrock & SNS.",
        max_height_px=210,
    )
with v2:
    render_story_image(
        "smart_highway_sensors_web.jpg",
        "Edge vision: roadside fog-warning gantries consuming FogSense alerts.",
        max_height_px=210,
    )

st.code(
    """
    USER (Commuter / Authority / Judge)
      |
      v
    FRONTEND: Streamlit (Hosted on AWS App Runner / ECS Fargate / EC2)
      |
      v
    AMAZON API GATEWAY (HTTP API v2)
      |
      v
    AWS LAMBDA (aws/lambda_function.py)
      |---> Amazon SageMaker Runtime  (optional remote RF endpoint; local Joblib fallback)
      |---> Amazon Bedrock Runtime    (English / Hindi AI safety copilot via Converse API)
      |---> Amazon DynamoDB           (predictions, weather snapshots & alert history tables)
      |---> Amazon S3                 (datasets, sample_weather.csv & trained fog_model.joblib)
      |---> Amazon SNS                (deduplicated HIGH/CRITICAL email alerts)
      |
      v
    AMAZON CLOUDWATCH (Structured JSON Logs, Latency & Risk Metrics, Error Alarms)
    """,
    language="text",
)

st.markdown("### 6. AWS Services — Genuine Roles & Live Status")
svc_cols = st.columns(2)
for idx, (key, info) in enumerate(aws_status["services"].items()):
    with svc_cols[idx % 2]:
        dot = "#22C55E" if info["active"] else "#64748B"
        label = "Active" if info["active"] else "Demo / Standby"
        lbl_color = "#15803D" if info["active"] else "#64748B"
        card = (
            '<div class="fs-factor-row">'
            '<div style="display:flex; justify-content:space-between; align-items:center;">'
            f'<b style="font-size:0.92rem;">{html.escape(info["label"])}</b>'
            f'<span style="font-size:0.75rem; color:{lbl_color}; display:inline-flex; align-items:center; gap:5px; font-weight:600;">'
            f'<span style="width:7px; height:7px; border-radius:50%; background:{dot}; display:inline-block;"></span>{label}</span>'
            '</div>'
            f'<div style="font-size:0.80rem; margin-top:3px; opacity:0.9;">{html.escape(info["role"])}</div>'
            f'<div style="font-size:0.72rem; margin-top:3px; opacity:0.7;">Target: <code>{html.escape(info["target"])}</code></div>'
            '</div>'
        )
        st.markdown(card, unsafe_allow_html=True)

st.markdown('<div class="fs-divider"></div>', unsafe_allow_html=True)

st.markdown("### 7. Estimated AWS Hackathon Monthly Cost (Well-Architected)")
cost_df = pd.DataFrame(
    [
        {"AWS Service": "AWS Lambda + API Gateway", "Usage Assumption": "~50k req/month (1 GB)", "Est. Monthly Cost": "~$0 (Free Tier)"},
        {"AWS Service": "Amazon DynamoDB", "Usage Assumption": "On-Demand, < 200k writes", "Est. Monthly Cost": "~$0 – $1"},
        {"AWS Service": "Amazon S3", "Usage Assumption": "Models & datasets (< 2 GB)", "Est. Monthly Cost": "< $0.10"},
        {"AWS Service": "Amazon SNS", "Usage Assumption": "Email notifications (< 1k/mo)", "Est. Monthly Cost": "~$0 (Free Tier)"},
        {"AWS Service": "Amazon CloudWatch", "Usage Assumption": "14-day logs + 1 alarm", "Est. Monthly Cost": "~$0 – $1"},
        {"AWS Service": "Amazon Bedrock", "Usage Assumption": "~2k safety Q&A turns", "Est. Monthly Cost": "~$1 – $5"},
        {"AWS Service": "App Runner / EC2 t3.small", "Usage Assumption": "Streamlit web host", "Est. Monthly Cost": "~$12 – $25"},
    ]
)
st.dataframe(cost_df, width="stretch", hide_index=True)
st.caption("Estimates are illustrative for a hackathon/pilot scale in `ap-south-1`; check the AWS Pricing Calculator for exact production quotes.")

st.markdown("### 8. 3-Minute Winning Judge Demo Script")
st.markdown(
    """
    1. **Overview + Theme Toggle:** Show the live Open-Meteo feed, animated hero highway, KPI strip, and toggle **Light Mode (Daylight)** ↔ **Midnight Dark** in the sidebar.
    2. **Route Planner:** Pick **Delhi → Agra** to show the **24-hour dual-city fog risk heatmap**, recommended lower-risk departure window, and downloadable Trip Safety Brief.
    3. **Fog Prediction + What-If Simulator:** Click **Dense Inversion (Agra 5 AM)**, toggle **Measured Visibility** to prove zero leakage, and point to the live **What-If Sensitivity Curve**.
    4. **Risk Map:** Toggle between **Model-Predicted Fog Risk** and **Observed Visibility Band** across 10 Indo-Gangetic cities.
    5. **AI Safety Assistant (English / हिंदी):** Switch to **हिंदी (Hindi)** and click **Check Selected Route** to show inclusive bilingual safety guidance.
    6. **Alert Centre + Historical Analytics:** Trigger a test alert twice to prove **deduplication**, then show the **ML Evaluation** confusion matrix and honest `data_card.md` transparency.
    """
)
