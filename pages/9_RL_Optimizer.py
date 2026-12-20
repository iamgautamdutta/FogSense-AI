"""Experimental RL Departure Optimizer (FogSense RL — Q-Learning)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import CITIES, RISK_COLORS
from ml.rl_departure import load_rl_report, recommend_departure_action, train_and_evaluate_rl_departure
from services.forecast_service import forecast_fog_horizons
from ui.components import render_hero, render_mode_banner, render_sidebar_brand
from ui.theme import inject_theme, is_light_mode

try:
    st.set_page_config(page_title="RL Departure Optimizer — FogSense AI", page_icon="F", layout="wide")
except Exception:
    pass

inject_theme()
render_sidebar_brand()

render_hero(
    eyebrow="Experimental Decision Support · Tabular Q-Learning",
    title="FogSense RL Departure Optimizer",
    subtitle=(
        "Explore an experimental Reinforcement Learning agent that recommends whether to depart now "
        "or wait 1–3 hours using ML fog-risk forecasts. Supervised ML classifies fog; RL explores departure timing."
    ),
    bg_image="smart_highway_sensors_web.jpg",
    pills=["EXPERIMENTAL", "Q-Learning Policy", "3-Baseline Benchmark", "Simulated Episodes"],
)

st.warning(
    "**EXPERIMENTAL DECISION SUPPORT ONLY.** This Q-Learning agent is trained and evaluated solely "
    "on **simulated historical weather episodes** — it has NOT been field-tested on real travelers and "
    "does NOT prove improved real-world safety. Always obey official IMD and expressway traffic advisories."
)

c1, c2, c3 = st.columns([1.4, 1.0, 1.0])
with c1:
    city = st.selectbox("Departure City", options=list(CITIES.keys()), index=0, key="rl_city")
with c2:
    waited_hours = st.selectbox("Hours Already Waited", options=[0, 1, 2, 3], index=0, key="rl_waited")
with c3:
    st.markdown("<div style='height:1.72rem'></div>", unsafe_allow_html=True)
    retrain = st.button("Re-Run RL Sim", width="stretch")

if retrain:
    with st.spinner("Training & evaluating tabular Q-Learning across 4,000 simulated episodes..."):
        train_and_evaluate_rl_departure(n_train_episodes=4000, n_eval_episodes=800, save_artifacts=True)
    st.success("Updated Q-Learning policy and benchmark report.")

with st.spinner(f"Fetching forecast risk trajectory for {city}..."):
    fc = forecast_fog_horizons(city, horizons=[0, 1, 3, 6, 12, 24])

render_mode_banner(weather_is_live=fc.get("is_live"))

if fc.get("error") or not fc.get("points"):
    st.error(fc.get("error", "Unable to retrieve forecast points for RL recommendation."))
    st.stop()

pts = fc["points"]
hourly_ranks = [int(p["risk_rank"]) for p in pts]
cur_hour = 6
try:
    cur_hour = int(str(pts[0]["timestamp"])[11:13])
except Exception:
    cur_hour = 6

rec = recommend_departure_action(
    hourly_ranks=hourly_ranks,
    current_hour=cur_hour,
    waited_hours=int(waited_hours),
)

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.metric("Experimental Action", rec["recommended_action"])
with k2:
    st.metric("Current Risk (ML)", rec["current_risk_level"].replace(" RISK", ""))
with k3:
    st.metric("Next Forecast Risk", rec["next_hour_risk_level"].replace(" RISK", ""))
with k4:
    st.metric("Recommended Wait", f"{rec['recommended_wait_hours']} hr")

st.caption(rec["disclaimer"])

# Q-values bar chart
q_vals = rec.get("q_values", {})
if q_vals:
    light = is_light_mode()
    txt_col = "#0F172A" if light else "#E2E8F0"
    grid_col = "rgba(100,116,139,0.22)" if light else "rgba(148,163,184,0.18)"
    fig = go.Figure(
        go.Bar(
            x=list(q_vals.keys()),
            y=list(q_vals.values()),
            marker_color=["#38BDF8" if k == rec["recommended_action"] else "#64748B" for k in q_vals.keys()],
            text=[f"{v:.2f}" for v in q_vals.values()],
            textposition="outside",
            textfont=dict(color=txt_col),
        )
    )
    fig.update_layout(
        title=dict(text="Estimated Action Q-Values (Higher = Better Simulated Tradeoff)", font=dict(color=txt_col, size=15)),
        height=320,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=txt_col),
        xaxis=dict(tickfont=dict(color=txt_col)),
        yaxis=dict(tickfont=dict(color=txt_col), gridcolor=grid_col),
        margin=dict(l=24, r=24, t=48, b=36),
    )
    st.plotly_chart(fig, width="stretch", theme=None)

st.markdown('<div class="fs-divider"></div>', unsafe_allow_html=True)
st.markdown('<div class="fs-section-title">Simulation Benchmark: FogSense RL vs. 3 Baselines</div>', unsafe_allow_html=True)

report = load_rl_report()
if report and report.get("comparison"):
    comp_df = pd.DataFrame(report["comparison"]).rename(
        columns={
            "strategy": "Strategy",
            "avg_fog_exposure": "Avg Fog Exposure",
            "avg_wait_hours": "Avg Wait (h)",
            "high_risk_departure_rate": "High-Risk Rate",
            "severe_departure_rate": "Severe Rate",
            "mean_reward": "Mean Reward",
        }
    )
    comp_df["High-Risk Rate"] = comp_df["High-Risk Rate"].map(lambda x: f"{x * 100:.1f}%")
    comp_df["Severe Rate"] = comp_df["Severe Rate"].map(lambda x: f"{x * 100:.1f}%")
    st.dataframe(comp_df, width="stretch", hide_index=True)
    st.caption(
        f"Evaluated on `{report['eval_episodes']}` held-out simulated episodes "
        f"(`{report['train_episodes']}` training episodes, `{report['states_learned']}` discrete states learned). "
        "Note: Oracle lookahead baselines naturally achieve higher reward because they inspect future hours directly, "
        "whereas reactive Q-Learning uses only current + next-hour risk state."
    )
else:
    st.info("No saved RL report found yet. Click **Re-Run RL Sim** above to train and evaluate.")
