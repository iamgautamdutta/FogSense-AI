"""Smart Route Trip Planner — 24-hour dual-city fog risk & best departure window."""

from __future__ import annotations

import html
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import CITIES, DEFAULT_ROUTES, RISK_COLORS
from services.route_service import assess_route_segments, format_trip_brief_markdown, plan_corridor_trip
from ui.charts import make_corridor_timeline_heatmap
from ui.components import (
    render_hero,
    render_mode_banner,
    render_sidebar_brand,
    render_story_image,
    risk_badge_html,
)
from ui.theme import inject_theme

try:
    st.set_page_config(page_title="Route Planner — FogSense AI", page_icon="F", layout="wide")
except Exception:
    pass

inject_theme()
render_sidebar_brand()

render_hero(
    eyebrow="Decision Support · 24-Hour Corridor Timing",
    title="Smart Winter Route Planner",
    subtitle=(
        "Plan intercity winter drives with confidence. Compare hour-by-hour ML fog risk across "
        "both your origin and destination to find lower-risk departure windows and caution buffers."
    ),
    bg_image="commuter_safety_hero_web.jpg",
    pills=["Dual-City Forecast", "Best 3-Hour Window", "Shareable Trip Brief"],
)

# Corridor selector
r1, r2, r3 = st.columns([1.3, 1.3, 1.7])
with r1:
    origin = st.selectbox("Origin City", options=list(CITIES.keys()), index=0, key="rp_origin")
with r2:
    dest_list = [c for c in CITIES.keys() if c != origin]
    dest = st.selectbox("Destination City", options=dest_list, index=0, key="rp_dest")
with r3:
    preset = st.selectbox(
        "Popular Expressways",
        options=["Custom"] + [f"{r['origin']} → {r['destination']} ({r['highway']})" for r in DEFAULT_ROUTES],
    )
    if preset != "Custom":
        origin = preset.split(" → ")[0].strip()
        dest = preset.split(" → ")[1].split(" (")[0].strip()

with st.spinner(f"Analyzing 24-hour fog outlook for {origin} → {dest}..."):
    plan = plan_corridor_trip(origin, dest)

render_mode_banner(weather_is_live=plan.get("is_live"))

if plan.get("error"):
    st.error(plan["error"])
    st.stop()

st.markdown(
    '<div class="fs-kpi-grid">'
    f'<div class="fs-card"><div class="fs-kpi-label">Current Corridor Risk</div><div class="fs-kpi-value">{html.escape(plan["current_corridor_risk"].replace(" RISK", ""))}</div><div class="fs-kpi-sub" style="color:{RISK_COLORS[plan["current_corridor_risk"]]};">{html.escape(plan["source_label"])}</div></div>'
    f'<div class="fs-card"><div class="fs-kpi-label">Best 3-Hr Window</div><div class="fs-kpi-value" style="font-size:1.18rem; white-space:normal;">{html.escape(plan["best_window"])}</div><div class="fs-kpi-sub" style="color:#16A34A;">Lowest model risk: {html.escape(plan["best_window_risk"])}</div></div>'
    f'<div class="fs-card"><div class="fs-kpi-label">Fog-Adjusted Drive</div><div class="fs-kpi-value">~{plan["estimated_caution_hours"]} hrs</div><div class="fs-kpi-sub">Normal ~{plan["base_hours"]} hrs · {plan["distance_km"]} km</div></div>'
    f'<div class="fs-card"><div class="fs-kpi-label">Elevated Hours (24h)</div><div class="fs-kpi-value">{plan["high_risk_hours"]} / {len(plan["timeline_df"])}</div><div class="fs-kpi-sub">Rated High or Severe</div></div>'
    '</div>',
    unsafe_allow_html=True,
)

# 24-hour heatmap (theme=None preserves our custom Dark/Light palette ticks!)
st.plotly_chart(
    make_corridor_timeline_heatmap(plan["timeline_df"], plan["origin"], plan["destination"]),
    width="stretch",
    theme=None,
)
st.caption(
    "Note: This window reflects **ML model-predicted fog risk** using forecasted meteorological inputs (zero visibility leakage). "
    "It does not guarantee safe driving conditions — always verify official IMD and expressway advisories before departing."
)

# Action bar + export brief
b1, b2 = st.columns([1.4, 1.0])
with b1:
    st.markdown(
        f'<div class="fs-card">'
        f'<div class="fs-kpi-label">Recommended Departure Guidance</div>'
        f'<div style="margin:0.35rem 0 0.55rem 0;">{risk_badge_html(plan["best_window_risk"], "Best Window: ")}</div>'
        f'<div style="font-size:0.88rem; line-height:1.5;">Leaving between <b>{html.escape(plan["best_window"])}</b> offers the lowest combined fog-risk score '
        f'along the <b>{html.escape(plan["origin"])} → {html.escape(plan["destination"])}</b> corridor over the next 24 hours. '
        f'Build in an extra <b>{round(plan["estimated_caution_hours"] - plan["base_hours"], 1)} hr</b> caution buffer if departing immediately.</div>'
        '</div>',
        unsafe_allow_html=True,
    )
with b2:
    brief_md = format_trip_brief_markdown(plan)
    st.download_button(
        "Download Safety Brief",
        data=brief_md.encode("utf-8"),
        file_name=f"fogsense_{origin.lower()}_{dest.lower()}_brief.md",
        mime="text/markdown",
        type="primary",
        width="stretch",
    )
    render_story_image(
        "india_fog_corridor_web.jpg",
        "Dawn aerial fog drifting across North India plains beside a glowing expressway.",
        max_height_px=155,
    )

with st.expander("View Hourly Dual-City Forecast Table"):
    tdf = plan["timeline_df"][
        ["hour_label", "origin_risk", "dest_risk", "corridor_risk", "origin_temp_c", "dest_temp_c", "origin_vis_m", "dest_vis_m"]
    ].rename(
        columns={
            "hour_label": "Time (IST)",
            "origin_risk": f"{plan['origin']} Risk",
            "dest_risk": f"{plan['destination']} Risk",
            "corridor_risk": "Combined Corridor",
            "origin_temp_c": f"{plan['origin']} (°C)",
            "dest_temp_c": f"{plan['destination']} (°C)",
            "origin_vis_m": f"{plan['origin']} Vis (m)",
            "dest_vis_m": f"{plan['destination']} Vis (m)",
        }
    )
    st.dataframe(tdf, width="stretch", hide_index=True)

if plan.get("alternative_windows"):
    st.markdown('<div class="fs-divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="fs-section-title">Alternative Departure Windows Comparison</div>', unsafe_allow_html=True)
    import pandas as pd

    st.dataframe(pd.DataFrame(plan["alternative_windows"]), width="stretch", hide_index=True)

if plan.get("spatial_caveat"):
    st.info(
        f"**Journey Exposure Index (24h avg):** `{plan.get('journey_exposure_index', 0)} / 100` · "
        f"**Estimated Risk Caveat:** {plan['spatial_caveat']}"
    )

# Corridor Road-Segment Regional Risk Assessment (honest endpoint vs interpolated labeling)
st.markdown('<div class="fs-divider"></div>', unsafe_allow_html=True)
st.markdown('<div class="fs-section-title">Corridor Road-Segment Risk Estimate</div>', unsafe_allow_html=True)
seg_offset = st.slider("Inspect Departure Offset (hours ahead)", min_value=0, max_value=12, value=0, key="rp_seg_offset")
seg_report = assess_route_segments(origin, dest, departure_offset_hours=int(seg_offset))
if not seg_report.get("error"):
    segs = seg_report["segments"]
    seg_df = seg_report["segments_df"]
    m_col, t_col = st.columns([1.15, 1.35])
    with m_col:
        fig_seg = go.Figure()
        fig_seg.add_trace(
            go.Scattergeo(
                lat=seg_df["latitude"],
                lon=seg_df["longitude"],
                mode="lines+markers+text",
                line=dict(width=3, color="#38BDF8"),
                marker=dict(
                    size=[14 if b != "interpolated_regional_estimate" else 10 for b in seg_df["data_basis"]],
                    color=[RISK_COLORS.get(r, "#38BDF8") for r in seg_df["predicted_risk"]],
                    line=dict(width=1.5, color="#FFFFFF"),
                ),
                text=[f"km {k}" for k in seg_df["km_marker"]],
                textposition="top right",
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Risk: %{customdata[1]} (Score %{customdata[2]}/100)<br>"
                    "Basis: %{customdata[3]}<extra></extra>"
                ),
                customdata=seg_df[["location", "predicted_risk", "risk_score_0_100", "data_basis"]].to_numpy(),
            )
        )
        fig_seg.update_geos(
            fitbounds="locations",
            visible=True,
            showcountries=True,
            countrycolor="rgba(148,163,184,0.45)",
            showland=True,
            landcolor="rgba(30,41,59,0.22)",
            bgcolor="rgba(0,0,0,0)",
        )
        fig_seg.update_layout(
            height=300,
            margin=dict(l=0, r=0, t=10, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_seg, width="stretch", theme=None)
    with t_col:
        st.caption(
            f"**Overall Regional Score:** `{seg_report['overall_route_risk_score']} / 100` · "
            f"Worst Segment: **`{seg_report['overall_risk_level']}`**"
        )
        show_seg = seg_df[["km_marker", "location", "predicted_risk", "risk_score_0_100", "measured_visibility_m", "data_basis"]].rename(
            columns={
                "km_marker": "KM",
                "location": "Segment",
                "predicted_risk": "Est. Risk",
                "risk_score_0_100": "Score",
                "measured_visibility_m": "Measured Vis (m)",
                "data_basis": "Data Basis",
            }
        )
        st.dataframe(show_seg, width="stretch", hide_index=True)
    st.caption(seg_report["disclaimer"])
