"""Route trip planner service: 24-hour corridor fog forecast & best departure window."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Tuple

import pandas as pd

from config import RISK_RANK
from ml.predict import predict_fog_risk
from ml.preprocessing import compute_dew_point_c
from services.weather_service import get_city_weather

# Approximate road distances (km) & normal clear-weather highway times (hours)
ROUTE_BASELINES: Dict[Tuple[str, str], Dict[str, float]] = {
    ("Delhi", "Agra"): {"distance_km": 165, "base_hours": 3.0},
    ("Delhi", "Chandigarh"): {"distance_km": 245, "base_hours": 4.5},
    ("Delhi", "Jaipur"): {"distance_km": 275, "base_hours": 5.0},
    ("Agra", "Lucknow"): {"distance_km": 302, "base_hours": 4.5},
    ("Chandigarh", "Amritsar"): {"distance_km": 230, "base_hours": 4.0},
    ("Delhi", "Lucknow"): {"distance_km": 555, "base_hours": 7.5},
    ("Lucknow", "Varanasi"): {"distance_km": 320, "base_hours": 5.5},
    ("Kanpur", "Lucknow"): {"distance_km": 88, "base_hours": 2.0},
    ("Chandigarh", "Ludhiana"): {"distance_km": 100, "base_hours": 2.0},
}

RISK_BUFFER_MULT = {
    "LOW RISK": 1.0,
    "MODERATE RISK": 1.15,
    "HIGH RISK": 1.38,
    "SEVERE RISK": 1.65,
}


def _route_stats(origin: str, destination: str) -> Dict[str, float]:
    key = (origin, destination)
    rev = (destination, origin)
    if key in ROUTE_BASELINES:
        return ROUTE_BASELINES[key]
    if rev in ROUTE_BASELINES:
        return ROUTE_BASELINES[rev]
    return {"distance_km": 220, "base_hours": 4.0}


def plan_corridor_trip(origin: str, destination: str) -> Dict[str, Any]:
    """Compute a 24-hour dual-city fog risk timeline and recommend a lower-risk departure window."""
    origin_w = get_city_weather(origin)
    dest_w = get_city_weather(destination)
    if origin_w.get("error") or dest_w.get("error"):
        return {"error": origin_w.get("error") or dest_w.get("error")}

    o_hourly = origin_w.get("hourly", [])[:24]
    d_hourly = dest_w.get("hourly", [])[:24]
    n_hours = min(len(o_hourly), len(d_hourly))
    if n_hours == 0:
        return {"error": "Hourly forecast series unavailable for this route."}

    rows: List[Dict[str, Any]] = []
    for idx in range(n_hours):
        oh = o_hourly[idx]
        dh = d_hourly[idx]
        t_str = str(oh.get("time", ""))
        try:
            dt = datetime.fromisoformat(t_str)
            hour = dt.hour
            month = dt.month
            hour_label = dt.strftime("%I %p").lstrip("0") or "12 AM"
        except Exception:
            hour = (6 + idx) % 24
            month = 1
            hour_label = f"{hour:02d}:00"

        o_temp = float(oh.get("temperature_c") if oh.get("temperature_c") is not None else origin_w["temperature_c"])
        o_rh = float(oh.get("humidity_pct") if oh.get("humidity_pct") is not None else origin_w["humidity_pct"])
        o_dew = float(oh.get("dew_point_c") if oh.get("dew_point_c") is not None else compute_dew_point_c(o_temp, o_rh))
        o_wind = float(oh.get("wind_speed_kmh") if oh.get("wind_speed_kmh") is not None else origin_w["wind_speed_kmh"])
        o_pres = float(oh.get("pressure_hpa") if oh.get("pressure_hpa") is not None else origin_w["pressure_hpa"])

        d_temp = float(dh.get("temperature_c") if dh.get("temperature_c") is not None else dest_w["temperature_c"])
        d_rh = float(dh.get("humidity_pct") if dh.get("humidity_pct") is not None else dest_w["humidity_pct"])
        d_dew = float(dh.get("dew_point_c") if dh.get("dew_point_c") is not None else compute_dew_point_c(d_temp, d_rh))
        d_wind = float(dh.get("wind_speed_kmh") if dh.get("wind_speed_kmh") is not None else dest_w["wind_speed_kmh"])
        d_pres = float(dh.get("pressure_hpa") if dh.get("pressure_hpa") is not None else dest_w["pressure_hpa"])

        op = predict_fog_risk(
            {"temperature_c": o_temp, "dew_point_c": o_dew, "humidity_pct": o_rh, "wind_speed_kmh": o_wind, "pressure_hpa": o_pres, "hour_of_day": hour, "month": month},
            city=origin,
            use_sagemaker_if_available=False,
        )
        dp = predict_fog_risk(
            {"temperature_c": d_temp, "dew_point_c": d_dew, "humidity_pct": d_rh, "wind_speed_kmh": d_wind, "pressure_hpa": d_pres, "hour_of_day": hour, "month": month},
            city=destination,
            use_sagemaker_if_available=False,
        )

        o_rank = RISK_RANK[op["risk_level"]]
        d_rank = RISK_RANK[dp["risk_level"]]
        corridor_risk = op["risk_level"] if o_rank >= d_rank else dp["risk_level"]
        corridor_rank = max(o_rank, d_rank)
        elevated_score = max(
            op["probabilities"]["HIGH RISK"] + op["probabilities"]["SEVERE RISK"],
            dp["probabilities"]["HIGH RISK"] + dp["probabilities"]["SEVERE RISK"],
        )

        rows.append(
            {
                "time": t_str,
                "hour_label": hour_label,
                "hour": hour,
                "origin_risk": op["risk_level"],
                "origin_rank": o_rank,
                "dest_risk": dp["risk_level"],
                "dest_rank": d_rank,
                "corridor_risk": corridor_risk,
                "corridor_rank": corridor_rank,
                "elevated_prob": round(elevated_score, 4),
                "origin_vis_m": oh.get("visibility_m"),
                "dest_vis_m": dh.get("visibility_m"),
                "origin_temp_c": round(o_temp, 1),
                "dest_temp_c": round(d_temp, 1),
            }
        )

    timeline_df = pd.DataFrame(rows)

    # Identify best consecutive 3-hour departure window (lowest combined rank + fog probability)
    best_idx = 0
    best_score = 999.0
    if len(rows) >= 3:
        for i in range(len(rows) - 2):
            win = rows[i : i + 3]
            score = sum(r["corridor_rank"] + r["elevated_prob"] for r in win)
            if score < best_score:
                best_score = score
                best_idx = i
        best_window = f"{rows[best_idx]['hour_label']} – {rows[best_idx + 2]['hour_label']}"
        best_risk = max((rows[i]["corridor_risk"] for i in range(best_idx, best_idx + 3)), key=lambda r: RISK_RANK[r])
    else:
        best_window = rows[0]["hour_label"]
        best_risk = rows[0]["corridor_risk"]

    stats = _route_stats(origin, destination)
    now_risk = rows[0]["corridor_risk"]
    est_hours_now = round(stats["base_hours"] * RISK_BUFFER_MULT[now_risk], 1)

    # Rank alternative 3-hour departure windows for side-by-side comparison
    window_candidates: List[Dict[str, Any]] = []
    if len(rows) >= 3:
        for i in range(0, len(rows) - 2, 2):
            win = rows[i : i + 3]
            w_risk = max((r["corridor_risk"] for r in win), key=lambda r: RISK_RANK[r])
            avg_prob = round(sum(r["elevated_prob"] for r in win) / 3.0 * 100.0, 1)
            exposure_score = round(sum(r["corridor_rank"] for r in win) / 9.0 * 100.0, 0)
            window_candidates.append(
                {
                    "Window": f"{win[0]['hour_label']} – {win[2]['hour_label']}",
                    "Peak Risk": w_risk,
                    "Avg High+Sev Prob (%)": avg_prob,
                    "Exposure Index (0-100)": int(exposure_score),
                    "Est. Drive (hrs)": round(stats["base_hours"] * RISK_BUFFER_MULT[w_risk], 1),
                    "Data Type": "Forecast (City-level)",
                    "_sort_key": sum(r["corridor_rank"] + r["elevated_prob"] for r in win),
                }
            )
        window_candidates.sort(key=lambda w: w["_sort_key"])
        for wc in window_candidates:
            wc.pop("_sort_key", None)

    avg_exposure_24h = int(round(float(timeline_df["corridor_rank"].mean()) / 3.0 * 100.0))

    return {
        "origin": origin_w["city"],
        "destination": dest_w["city"],
        "is_live": bool(origin_w.get("is_live") and dest_w.get("is_live")),
        "source_label": "LIVE (Open-Meteo)" if (origin_w.get("is_live") and dest_w.get("is_live")) else "DEMO SAMPLE / Mixed",
        "observed_at": origin_w.get("observed_at"),
        "fetched_at": origin_w.get("fetched_at"),
        "distance_km": stats["distance_km"],
        "base_hours": stats["base_hours"],
        "estimated_caution_hours": est_hours_now,
        "current_corridor_risk": now_risk,
        "best_window": best_window,
        "best_window_risk": best_risk,
        "alternative_windows": window_candidates[:5],
        "journey_exposure_index": avg_exposure_24h,
        "timeline_df": timeline_df,
        "high_risk_hours": int((timeline_df["corridor_rank"] >= 2).sum()),
        "spatial_caveat": (
            "Estimated from origin & destination city-level weather forecasts only. "
            "Localized mid-route highway segments near rivers, canals, or fields may experience denser fog."
        ),
    }


def format_trip_brief_markdown(plan: Dict[str, Any]) -> str:
    """Export a shareable Markdown trip safety brief."""
    return (
        f"# FogSense AI — Winter Trip Safety Brief\n\n"
        f"**Route:** {plan['origin']} -> {plan['destination']} (~{plan['distance_km']} km)\n"
        f"**Data Source:** {plan['source_label']}\n"
        f"**Current Corridor Risk (Model):** {plan['current_corridor_risk']}\n"
        f"**Recommended Lower-Risk Window:** {plan['best_window']} ({plan['best_window_risk']})\n"
        f"**Clear-Weather Estimate:** ~{plan['base_hours']} hrs | **Fog-Adjusted Caution Estimate:** ~{plan['estimated_caution_hours']} hrs\n"
        f"**High/Severe Hours in Next 24h:** {plan['high_risk_hours']} / {len(plan['timeline_df'])}\n\n"
        f"## Precautions\n"
        f"- Use low-beam headlights and fog lamps (avoid high beams).\n"
        f"- Keep 3-4x normal following distance.\n"
        f"- Avoid overtaking or stopping on the carriageway.\n"
        f"- Always verify official IMD weather warnings and expressway traffic advisories before departing.\n"
    )
