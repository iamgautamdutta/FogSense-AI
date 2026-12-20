"""Theme-aware interactive Plotly charts & offline-safe North India map for FogSense AI."""

from __future__ import annotations

from typing import Dict, List

import pandas as pd
import plotly.graph_objects as go

from config import RISK_COLORS, RISK_LEVELS
from ui.theme import is_light_mode


def _plot_palette() -> Dict[str, str]:
    """Return dynamic chart colors matching the active Light or Dark mode."""
    if is_light_mode():
        return {
            "plot_bg": "rgba(255, 255, 255, 0.82)",
            "font": "#17324D",
            "title": "#0B2036",
            "grid": "rgba(15, 41, 66, 0.08)",
            "zero": "rgba(15, 41, 66, 0.16)",
            "land": "#DDEAF6",
            "ocean": "#EEF5FC",
            "country": "rgba(2, 132, 199, 0.45)",
            "corridor": "rgba(2, 132, 199, 0.45)",
            "legend_bg": "rgba(255, 255, 255, 0.92)",
            "legend_border": "rgba(15, 41, 66, 0.18)",
            "marker_ring": "#FFFFFF",
            "text_label": "#0C2138",
            "gauge_bg": "rgba(226, 236, 246, 0.85)",
            "cm_low": "#EFF6FF",
            "cm_mid": "#38BDF8",
            "cm_high": "#0369A1",
            "cm_text": "#0B2036",
        }
    return {
        "plot_bg": "rgba(9, 20, 36, 0.56)",
        "font": "#E2E8F0",
        "title": "#F0F7FF",
        "grid": "rgba(125,211,252,0.08)",
        "zero": "rgba(125,211,252,0.14)",
        "land": "#0F213B",
        "ocean": "#06101E",
        "country": "rgba(125, 211, 252, 0.42)",
        "corridor": "rgba(125, 211, 252, 0.34)",
        "legend_bg": "rgba(9, 20, 36, 0.88)",
        "legend_border": "rgba(125,211,252,0.25)",
        "marker_ring": "#F8FAFC",
        "text_label": "#F0F7FF",
        "gauge_bg": "rgba(14,29,51,0.7)",
        "cm_low": "#0A192F",
        "cm_mid": "#0369A1",
        "cm_high": "#38BDF8",
        "cm_text": "#FFFFFF",
    }


def _base_layout(pal: Dict[str, str], **overrides) -> dict:
    base = dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=pal["plot_bg"],
        font=dict(color=pal["font"], family="Inter, sans-serif", size=12),
        margin=dict(l=42, r=24, t=44, b=38),
        xaxis=dict(gridcolor=pal["grid"], zerolinecolor=pal["zero"]),
        yaxis=dict(gridcolor=pal["grid"], zerolinecolor=pal["zero"]),
    )
    base.update(overrides)
    return base


def make_probability_bar_chart(probabilities: Dict[str, float]) -> go.Figure:
    """Horizontal bar chart of predicted probabilities across the 4 fog risk tiers."""
    pal = _plot_palette()
    labels = RISK_LEVELS
    short_labels = [lbl.replace(" RISK", "") for lbl in labels]
    vals = [float(probabilities.get(lbl, 0.0)) * 100.0 for lbl in labels]
    colors = [RISK_COLORS[lbl] for lbl in labels]

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=short_labels,
            orientation="h",
            marker=dict(color=colors, line=dict(color=pal["marker_ring"], width=0.8)),
            text=[f"{v:.1f}%" for v in vals],
            textposition="outside",
            cliponaxis=False,
            customdata=labels,
            hovertemplate="%{customdata}: <b>%{x:.1f}%</b><extra></extra>",
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=pal["plot_bg"],
        font=dict(color=pal["font"], family="Inter, sans-serif", size=11),
        margin=dict(l=12, r=42, t=42, b=38),
        title=dict(text="Class Probabilities", font=dict(size=13, color=pal["title"])),
        height=250,
        xaxis=dict(range=[0, 128], title="Probability (%)", gridcolor=pal["grid"], zerolinecolor=pal["zero"]),
        yaxis=dict(title="", automargin=True, gridcolor=pal["grid"], zerolinecolor=pal["zero"]),
    )
    return fig


def make_risk_gauge(risk_level: str, confidence: float) -> go.Figure:
    """Sleek semicircular fog risk gauge."""
    pal = _plot_palette()
    idx_score = {"LOW RISK": 15, "MODERATE RISK": 42, "HIGH RISK": 70, "SEVERE RISK": 92}.get(risk_level, 50)
    bar_color = RISK_COLORS.get(risk_level, "#38BDF8")

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=idx_score,
            number={"suffix": "", "font": {"size": 30, "color": pal["title"]}},
            title={
                "text": (
                    f"{risk_level}<br>"
                    f"<span style='font-size:12px;color:{pal['font']}'>{confidence*100:.1f}% confidence</span>"
                ),
                "font": {"size": 14, "color": bar_color},
            },
            gauge={
                "axis": {"range": [0, 100], "tickcolor": pal["font"], "tickvals": [0, 25, 50, 75, 100]},
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": pal["gauge_bg"],
                "borderwidth": 1,
                "bordercolor": pal["legend_border"],
                "steps": [
                    {"range": [0, 28], "color": "rgba(34,197,94,0.22)"},
                    {"range": [28, 55], "color": "rgba(234,179,8,0.22)"},
                    {"range": [55, 80], "color": "rgba(249,115,22,0.24)"},
                    {"range": [80, 100], "color": "rgba(239,68,68,0.26)"},
                ],
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=pal["font"], family="Inter, sans-serif"),
        margin=dict(l=34, r=38, t=58, b=18),
        height=250,
    )
    return fig


def make_hourly_trend_chart(hourly_rows: List[Dict]) -> go.Figure:
    """Dual-axis 24h temperature, dew point & humidity chart."""
    pal = _plot_palette()
    df = pd.DataFrame(hourly_rows)
    if df.empty:
        fig = go.Figure()
        fig.update_layout(**_base_layout(pal, title="No hourly forecast data available", height=300))
        return fig

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["time"],
            y=df["temperature_c"],
            name="Temp (°C)",
            mode="lines+markers",
            line=dict(color="#0284C7" if is_light_mode() else "#38BDF8", width=2.5),
            marker=dict(size=4),
        )
    )
    if "dew_point_c" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df["time"],
                y=df["dew_point_c"],
                name="Dew Point (°C)",
                mode="lines",
                line=dict(color="#7C3AED" if is_light_mode() else "#A78BFA", width=2, dash="dash"),
            )
        )
    fig.add_trace(
        go.Bar(
            x=df["time"],
            y=df["humidity_pct"],
            name="Humidity (%)",
            yaxis="y2",
            marker=dict(color="rgba(2, 132, 199, 0.16)" if is_light_mode() else "rgba(56, 189, 248, 0.16)"),
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=pal["plot_bg"],
        font=dict(color=pal["font"], family="Inter, sans-serif", size=12),
        title=dict(text="24-Hour Temperature, Dew Point & Humidity Trend", font=dict(size=14, color=pal["title"])),
        height=325,
        margin=dict(l=44, r=44, t=48, b=42),
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
        xaxis=dict(gridcolor=pal["grid"]),
        yaxis=dict(title="°C", gridcolor=pal["grid"]),
        yaxis2=dict(title="Humidity (%)", overlaying="y", side="right", range=[0, 105], showgrid=False),
    )
    return fig


def make_visibility_hourly_chart(hourly_rows: List[Dict], threshold_m: int = 500) -> go.Figure:
    """Line chart showing 24h visibility forecast with safety threshold line."""
    pal = _plot_palette()
    df = pd.DataFrame(hourly_rows)
    if df.empty or "visibility_m" not in df.columns or df["visibility_m"].isna().all():
        fig = go.Figure()
        fig.update_layout(**_base_layout(pal, title="Hourly visibility unavailable", height=250))
        return fig

    line_col = "#0284C7" if is_light_mode() else "#7DD3FC"
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["time"],
            y=df["visibility_m"],
            name="Visibility (m)",
            mode="lines+markers",
            fill="tozeroy",
            fillcolor="rgba(2, 132, 199, 0.12)" if is_light_mode() else "rgba(56, 189, 248, 0.14)",
            line=dict(color=line_col, width=2.5),
            marker=dict(size=4),
        )
    )
    fig.add_hline(
        y=threshold_m,
        line_dash="dash",
        line_color="#F97316",
        annotation_text=f"Alert Threshold ({threshold_m} m)",
        annotation_font_color="#EA580C" if is_light_mode() else "#FDBA74",
    )
    fig.add_hline(
        y=200,
        line_dash="dot",
        line_color="#EF4444",
        annotation_text="Dense Fog (200 m)",
        annotation_font_color="#DC2626" if is_light_mode() else "#FCA5A5",
        annotation_position="bottom right",
    )
    fig.update_layout(
        **_base_layout(
            pal,
            title=dict(text="24-Hour Visibility Outlook (meters)", font=dict(size=14, color=pal["title"])),
            height=285,
            yaxis_title="Visibility (m)",
        )
    )
    return fig


def make_risk_map_figure(map_df: pd.DataFrame) -> go.Figure:
    """Interactive North India fog-risk map using built-in Scattergeo (100% offline-safe)."""
    pal = _plot_palette()
    fig = go.Figure()

    corridors = [
        ("Amritsar", "Ludhiana", "Chandigarh", "Delhi", "Agra", "Kanpur", "Lucknow", "Varanasi"),
        ("Delhi", "Jaipur"),
        ("Hisar", "Delhi"),
    ]
    coord_lookup = {
        str(row["city"]): (float(row["latitude"]), float(row["longitude"]))
        for _, row in map_df.iterrows()
    }
    for path in corridors:
        pts = [coord_lookup[c] for c in path if c in coord_lookup]
        if len(pts) >= 2:
            fig.add_trace(
                go.Scattergeo(
                    lat=[p[0] for p in pts],
                    lon=[p[1] for p in pts],
                    mode="lines",
                    line=dict(width=1.8, color=pal["corridor"]),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

    # Smart per-city label placement so neighbors (Ludhiana / Chandigarh / Amritsar) never overlap
    pos_map = {
        "Amritsar": "top left",
        "Ludhiana": "bottom left",
        "Chandigarh": "top right",
        "Hisar": "middle left",
        "Delhi": "top right",
        "Jaipur": "bottom center",
        "Agra": "bottom left",
        "Kanpur": "bottom center",
        "Lucknow": "top right",
        "Varanasi": "bottom right",
    }

    for level in RISK_LEVELS:
        sub = map_df[map_df["display_risk"] == level]
        if sub.empty:
            continue
        fig.add_trace(
            go.Scattergeo(
                lat=sub["latitude"],
                lon=sub["longitude"],
                mode="markers",
                marker=dict(size=sub["marker_size"] * 1.9, color=RISK_COLORS[level], opacity=0.22),
                hoverinfo="skip",
                showlegend=False,
            )
        )
        positions = [pos_map.get(str(c), "top center") for c in sub["city"]]
        fig.add_trace(
            go.Scattergeo(
                lat=sub["latitude"],
                lon=sub["longitude"],
                mode="markers+text",
                name=level,
                marker=dict(
                    size=sub["marker_size"] * 0.9,
                    color=RISK_COLORS[level],
                    opacity=0.96,
                    line=dict(width=1.6, color=pal["marker_ring"]),
                ),
                text=sub["city"],
                textposition=positions,
                textfont=dict(size=11, color=pal["text_label"]),
                customdata=sub[
                    [
                        "state",
                        "model_risk",
                        "observed_band",
                        "confidence_pct",
                        "vis_text",
                        "temp_c",
                        "humidity_pct",
                        "source_label",
                    ]
                ],
                hovertemplate=(
                    "<b>%{text}</b> (%{customdata[0]})<br>"
                    "Model Risk: <b>%{customdata[1]}</b> (%{customdata[3]}%)<br>"
                    "Observed Visibility Band: <b>%{customdata[2]}</b><br>"
                    "Measured Visibility: %{customdata[4]}<br>"
                    "Temp: %{customdata[5]}°C · RH: %{customdata[6]}%<br>"
                    "<i>%{customdata[7]}</i><extra></extra>"
                ),
            )
        )

    fig.update_layout(
        geo=dict(
            scope="asia",
            projection_type="mercator",
            center=dict(lat=28.5, lon=78.4),
            lataxis=dict(range=[23.6, 33.4], showgrid=True, gridcolor=pal["grid"]),
            lonaxis=dict(range=[72.2, 85.4], showgrid=True, gridcolor=pal["grid"]),
            showland=True,
            landcolor=pal["land"],
            showocean=True,
            oceancolor=pal["ocean"],
            showlakes=True,
            lakecolor=pal["ocean"],
            showcountries=True,
            countrycolor=pal["country"],
            countrywidth=1.2,
            coastlinecolor=pal["country"],
            coastlinewidth=1.0,
            bgcolor="rgba(0,0,0,0)",
            framecolor=pal["legend_border"],
            framewidth=1,
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=pal["font"], family="Inter, sans-serif"),
        margin=dict(l=8, r=8, t=20, b=52),
        height=495,
        legend=dict(
            bgcolor=pal["legend_bg"],
            bordercolor=pal["legend_border"],
            borderwidth=1,
            font=dict(color=pal["text_label"], size=11),
            orientation="h",
            yanchor="top",
            y=-0.04,
            xanchor="center",
            x=0.5,
        ),
    )
    return fig


def make_confusion_matrix_figure(cm: List[List[int]], labels: List[str]) -> go.Figure:
    """Annotated heatmap confusion matrix for ML model evaluation."""
    pal = _plot_palette()
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=labels,
            y=labels,
            colorscale=[[0, pal["cm_low"]], [0.45, pal["cm_mid"]], [1.0, pal["cm_high"]]],
            text=cm,
            texttemplate="%{text}",
            textfont=dict(size=14, color=pal["cm_text"]),
            hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
        )
    )
    fig.update_layout(
        **_base_layout(
            pal,
            title=dict(text="Held-Out Test Confusion Matrix (No Visibility Leakage)", font=dict(size=14, color=pal["title"])),
            xaxis_title="Predicted Risk",
            yaxis_title="Actual Risk",
            height=345,
        )
    )
    fig.update_yaxes(autorange="reversed")
    return fig


def make_feature_importance_figure(importances: List[Dict]) -> go.Figure:
    """Horizontal bar chart of Random Forest Gini feature importances."""
    pal = _plot_palette()
    top = importances[:10][::-1]
    fig = go.Figure(
        go.Bar(
            x=[float(i["importance"]) * 100.0 for i in top],
            y=[str(i["label"]) for i in top],
            orientation="h",
            marker=dict(
                color=[float(i["importance"]) for i in top],
                colorscale=[[0, "#0284C7"], [1, "#38BDF8" if is_light_mode() else "#7DD3FC"]],
            ),
            text=[f"{float(i['importance'])*100:.1f}%" for i in top],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(
        **_base_layout(
            pal,
            title=dict(text="Top Random Forest Feature Importances", font=dict(size=14, color=pal["title"])),
            xaxis_title="Relative Importance (%)",
            height=345,
        )
    )
    return fig


def make_history_trend_chart(hist_df: pd.DataFrame) -> go.Figure:
    """Stacked bar chart of daily fog predictions grouped by risk level."""
    pal = _plot_palette()
    if hist_df.empty:
        fig = go.Figure()
        fig.update_layout(**_base_layout(pal, title="No prediction history yet", height=280))
        return fig

    work = hist_df.copy()
    work["date"] = pd.to_datetime(work["timestamp"], errors="coerce", utc=True).dt.strftime("%Y-%m-%d")
    grouped = work.groupby(["date", "risk_level"]).size().reset_index(name="count")

    fig = go.Figure()
    for level in RISK_LEVELS:
        sub = grouped[grouped["risk_level"] == level]
        if sub.empty:
            continue
        fig.add_trace(
            go.Bar(
                x=sub["date"],
                y=sub["count"],
                name=level,
                marker_color=RISK_COLORS[level],
            )
        )
    fig.update_layout(
        **_base_layout(
            pal,
            barmode="stack",
            title=dict(text="Daily Prediction Volume by Fog Risk Tier", font=dict(size=14, color=pal["title"])),
            xaxis_title="Date (UTC)",
            yaxis_title="Predictions",
            height=330,
            legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5, font=dict(size=10)),
        )
    )
    return fig


def make_city_risk_chart(hist_df: pd.DataFrame) -> go.Figure:
    """High-risk & severe-risk share across monitored cities."""
    pal = _plot_palette()
    if hist_df.empty:
        fig = go.Figure()
        fig.update_layout(**_base_layout(pal, title="No city risk data yet", height=280))
        return fig

    work = hist_df.copy()
    work["is_elevated"] = work["risk_level"].isin(["HIGH RISK", "SEVERE RISK"]).astype(int)
    agg = work.groupby("city").agg(total=("risk_level", "count"), elevated=("is_elevated", "sum")).reset_index()
    agg["pct_elevated"] = (agg["elevated"] / agg["total"] * 100.0).round(1)
    agg = agg.sort_values("pct_elevated", ascending=True)

    fig = go.Figure(
        go.Bar(
            x=agg["pct_elevated"],
            y=agg["city"],
            orientation="h",
            marker=dict(
                color=agg["pct_elevated"],
                colorscale=[[0, "#22C55E"], [0.5, "#EAB308"], [0.75, "#F97316"], [1.0, "#EF4444"]],
                cmin=0,
                cmax=100,
            ),
            text=[f"{p:.0f}% ({e}/{t})" for p, e, t in zip(agg["pct_elevated"], agg["elevated"], agg["total"])],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(
        **_base_layout(
            pal,
            title=dict(text="High / Severe Fog Risk Frequency by City", font=dict(size=14, color=pal["title"])),
            xaxis_title="% of Predictions Rated High or Severe",
            xaxis_range=[0, 122],
            height=315,
        )
    )
    return fig


def make_sensitivity_curve_chart(sweep_df: pd.DataFrame, x_col: str, x_label: str) -> go.Figure:
    """Interactive What-If sensitivity curve showing how High+Severe risk responds."""
    pal = _plot_palette()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sweep_df[x_col],
            y=sweep_df["elevated_prob_pct"],
            name="High + Severe Fog Probability (%)",
            mode="lines+markers",
            fill="tozeroy",
            fillcolor="rgba(249, 115, 22, 0.16)",
            line=dict(color="#F97316", width=2.8),
            marker=dict(size=6, color="#EF4444"),
            hovertemplate=f"{x_label}: %{{x}}<br>High+Severe Prob: <b>%{{y:.1f}}%</b><extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sweep_df[x_col],
            y=sweep_df["low_prob_pct"],
            name="Low Risk Probability (%)",
            mode="lines",
            line=dict(color="#22C55E", width=2.2, dash="dash"),
            hovertemplate=f"{x_label}: %{{x}}<br>Low Risk Prob: <b>%{{y:.1f}}%</b><extra></extra>",
        )
    )
    fig.update_layout(
        **_base_layout(
            pal,
            title=dict(text=f"What-If Fog Sensitivity vs. {x_label}", font=dict(size=14, color=pal["title"])),
            xaxis_title=x_label,
            yaxis_title="Predicted Probability (%)",
            yaxis_range=[0, 108],
            height=305,
            legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
        )
    )
    return fig


def make_corridor_timeline_heatmap(timeline_df: pd.DataFrame, origin: str, destination: str) -> go.Figure:
    """24-hour dual-city corridor fog risk heatmap for departure window planning."""
    pal = _plot_palette()
    hours = timeline_df["hour_label"].tolist()
    short_code = {"LOW RISK": "L", "MODERATE RISK": "M", "HIGH RISK": "H", "SEVERE RISK": "S"}
    z = [
        timeline_df["origin_rank"].tolist(),
        timeline_df["dest_rank"].tolist(),
        timeline_df["corridor_rank"].tolist(),
    ]
    text = [
        [short_code.get(r, "?") for r in timeline_df["origin_risk"]],
        [short_code.get(r, "?") for r in timeline_df["dest_risk"]],
        [short_code.get(r, "?") for r in timeline_df["corridor_risk"]],
    ]
    full_text = [
        timeline_df["origin_risk"].tolist(),
        timeline_df["dest_risk"].tolist(),
        timeline_df["corridor_risk"].tolist(),
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=hours,
            y=[origin, destination, "Corridor"],
            colorscale=[
                [0.0, "#22C55E"],
                [0.33, "#EAB308"],
                [0.66, "#F97316"],
                [1.0, "#EF4444"],
            ],
            zmin=0,
            zmax=3,
            text=text,
            customdata=full_text,
            texttemplate="%{text}",
            textfont=dict(size=10, color="#0B1729"),
            showscale=False,
            hovertemplate="Location: <b>%{y}</b><br>Hour: %{x}<br>Risk: <b>%{customdata}</b><extra></extra>",
            xgap=2,
            ygap=5,
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=pal["plot_bg"],
        font=dict(color=pal["font"], family="Inter, sans-serif", size=11),
        title=dict(text=f"24h Fog Risk Timeline · {origin} → {destination}", font=dict(size=13, color=pal["title"]), x=0.02, y=0.95),
        margin=dict(l=18, r=18, t=58, b=52),
        height=245,
        xaxis=dict(
            title=dict(text="Local Time (IST) · L=Low, M=Mod, H=High, S=Severe", font=dict(color=pal["font"], size=11)),
            tickfont=dict(color=pal["font"], size=9.5),
            tickangle=-40,
        ),
        yaxis=dict(
            automargin=True,
            tickfont=dict(color=pal["title"], size=11),
        ),
    )
    return fig


def make_model_comparison_chart(leaderboard: List[Dict], metric: str = "macro_f1", title: str = "Model Comparison") -> go.Figure:
    """Grouped bar chart comparing benchmarked ML algorithms cleanly."""
    pal = _plot_palette()
    names = [r["model_name"] for r in leaderboard]
    vals = [float(r.get(metric, 0.0)) for r in leaderboard]
    winner = names[0] if names else ""
    colors = ["#22C55E" if n == winner else ("#0284C7" if is_light_mode() else "#38BDF8") for n in names]

    fig = go.Figure(
        go.Bar(
            x=names,
            y=vals,
            marker=dict(color=colors),
            text=[f"{v:.3f}" for v in vals],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(
        **_base_layout(
            pal,
            title=dict(text=title, font=dict(size=13, color=pal["title"])),
            height=290,
            yaxis_range=[0, max(vals + [0.85]) * 1.18],
            margin=dict(l=40, r=20, t=48, b=62),
            xaxis=dict(tickangle=-18, tickfont=dict(color=pal["font"], size=11), gridcolor=pal["grid"]),
            yaxis=dict(tickfont=dict(color=pal["font"], size=11), gridcolor=pal["grid"]),
        )
    )
    return fig


def make_safety_recall_chart(leaderboard: List[Dict]) -> go.Figure:
    """Grouped chart comparing HIGH recall, SEVERE recall, and Dangerous FNR."""
    pal = _plot_palette()
    names = [r["model_name"] for r in leaderboard]
    fig = go.Figure()
    fig.add_trace(go.Bar(name="HIGH Recall", x=names, y=[r["high_recall"] for r in leaderboard], marker_color="#F97316"))
    fig.add_trace(go.Bar(name="SEVERE Recall", x=names, y=[r["severe_recall"] for r in leaderboard], marker_color="#EF4444"))
    fig.add_trace(go.Bar(name="Dangerous FNR (Lower=Better)", x=names, y=[r["dangerous_fnr"] for r in leaderboard], marker_color="#64748B"))
    fig.update_layout(
        **_base_layout(
            pal,
            barmode="group",
            title=dict(text="Safety Metrics: HIGH/SEVERE Recall vs. Dangerous Fog FNR", font=dict(size=13, color=pal["title"])),
            height=315,
            yaxis_range=[0, 1.08],
            margin=dict(l=40, r=20, t=48, b=78),
            legend=dict(orientation="h", yanchor="top", y=-0.26, xanchor="center", x=0.5, font=dict(size=10)),
            xaxis=dict(tickangle=-16, tickfont=dict(color=pal["font"], size=10.5)),
            yaxis=dict(tickfont=dict(color=pal["font"], size=10.5), gridcolor=pal["grid"]),
        )
    )
    return fig


def make_multi_horizon_forecast_chart(forecast_df: pd.DataFrame, city: str) -> go.Figure:
    """Line + bar chart for Current, +1h, +3h, +6h, +12h fog severity forecast."""
    pal = _plot_palette()
    if forecast_df.empty:
        fig = go.Figure()
        fig.update_layout(**_base_layout(pal, title="Forecast unavailable", height=260))
        return fig

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=forecast_df["horizon_label"],
            y=forecast_df["elevated_prob_pct"],
            name="High+Severe Risk Prob (%)",
            marker_color=[RISK_COLORS.get(r, "#38BDF8") for r in forecast_df["predicted_risk"]],
            text=[f"{r.replace(' RISK','')}<br>{p:.0f}%" for r, p in zip(forecast_df["predicted_risk"], forecast_df["elevated_prob_pct"])],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(
        **_base_layout(
            pal,
            title=dict(text=f"Multi-Horizon Fog Forecast — {city} (Current → +12h)", font=dict(size=13, color=pal["title"])),
            yaxis_title="High + Severe Probability (%)",
            yaxis_range=[0, 122],
            height=285,
            margin=dict(l=44, r=20, t=48, b=42),
            xaxis=dict(tickfont=dict(color=pal["font"])),
            yaxis=dict(tickfont=dict(color=pal["font"]), gridcolor=pal["grid"]),
        )
    )
    return fig
