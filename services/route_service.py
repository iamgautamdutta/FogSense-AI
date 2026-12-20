"""Route trip planner service: 24-hour corridor fog forecast & best departure window."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Tuple

import pandas as pd

from config import CITIES, RISK_LEVELS, RISK_RANK
from ml.predict import predict_fog_risk
from ml.preprocessing import compute_dew_point_c
from services.weather_service import get_city_weather

# Named corridor waypoints for transparent regional segment interpolation.
# Intermediate waypoints carry NO road-level sensor readings and are strictly
# labeled `interpolated_regional_estimate`.
CORRIDOR_SEGMENTS: Dict[Tuple[str, str], List[Dict[str, Any]]] = {
    ("Delhi", "Agra"): [
        {"name": "Delhi (DND / Noida Link)", "lat": 28.5672, "lon": 77.2670, "frac": 0.0, "km": 0},
        {"name": "Greater Noida / Jewar Stretch", "lat": 28.1800, "lon": 77.5600, "frac": 0.32, "km": 53},
        {"name": "Aligarh / Tappal Plain", "lat": 27.9500, "lon": 77.6900, "frac": 0.52, "km": 86},
        {"name": "Mathura / Vrindavan Belt", "lat": 27.5100, "lon": 77.6900, "frac": 0.78, "km": 129},
        {"name": "Agra (Yamuna Expressway Exit)", "lat": 27.1767, "lon": 78.0081, "frac": 1.0, "km": 165},
    ],
    ("Delhi", "Chandigarh"): [
        {"name": "Delhi (Singhu Border)", "lat": 28.8400, "lon": 77.1200, "frac": 0.0, "km": 0},
        {"name": "Sonipat / Panipat (NH-44)", "lat": 29.3909, "lon": 76.9635, "frac": 0.34, "km": 83},
        {"name": "Karnal Agricultural Stretch", "lat": 29.6857, "lon": 76.9905, "frac": 0.51, "km": 125},
        {"name": "Ambala / Kurukshetra Corridor", "lat": 30.3752, "lon": 76.7821, "frac": 0.80, "km": 196},
        {"name": "Chandigarh (Zirakpur Entry)", "lat": 30.7333, "lon": 76.7794, "frac": 1.0, "km": 245},
    ],
    ("Delhi", "Jaipur"): [
        {"name": "Delhi / Gurugram (NH-48)", "lat": 28.4595, "lon": 77.0266, "frac": 0.0, "km": 0},
        {"name": "Manesar / Dharuhera", "lat": 28.2100, "lon": 76.7900, "frac": 0.25, "km": 69},
        {"name": "Behror / Neemrana", "lat": 27.8900, "lon": 76.2800, "frac": 0.52, "km": 143},
        {"name": "Shahpura / Kotputli", "lat": 27.3900, "lon": 75.9600, "frac": 0.78, "km": 215},
        {"name": "Jaipur Entry", "lat": 26.9124, "lon": 75.7873, "frac": 1.0, "km": 275},
    ],
    ("Agra", "Lucknow"): [
        {"name": "Agra (Expressway Start)", "lat": 27.1767, "lon": 78.0081, "frac": 0.0, "km": 0},
        {"name": "Firozabad / Mainpuri Stretch", "lat": 27.1500, "lon": 78.6500, "frac": 0.28, "km": 85},
        {"name": "Etawah / Kannauj Plain", "lat": 27.0500, "lon": 79.4500, "frac": 0.56, "km": 169},
        {"name": "Unnao / Bangarmau Belt", "lat": 26.9000, "lon": 80.2200, "frac": 0.80, "km": 242},
        {"name": "Lucknow Entry", "lat": 26.8467, "lon": 80.9462, "frac": 1.0, "km": 302},
    ],
    ("Chandigarh", "Amritsar"): [
        {"name": "Chandigarh Departure", "lat": 30.7333, "lon": 76.7794, "frac": 0.0, "km": 0},
        {"name": "Kharar / Ludhiana Approach", "lat": 30.8300, "lon": 76.1200, "frac": 0.36, "km": 83},
        {"name": "Phagwara / Jalandhar Belt", "lat": 31.3260, "lon": 75.5762, "frac": 0.65, "km": 150},
        {"name": "Beas River Crossing", "lat": 31.5100, "lon": 75.2800, "frac": 0.82, "km": 189},
        {"name": "Amritsar Entry", "lat": 31.6340, "lon": 74.8723, "frac": 1.0, "km": 230},
    ],
}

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


def _get_corridor_waypoints(origin: str, destination: str, dist_km: float) -> List[Dict[str, Any]]:
    """Return known highway waypoints or evenly spaced interpolated points."""
    if (origin, destination) in CORRIDOR_SEGMENTS:
        return [dict(w) for w in CORRIDOR_SEGMENTS[(origin, destination)]]
    if (destination, origin) in CORRIDOR_SEGMENTS:
        rev = list(reversed(CORRIDOR_SEGMENTS[(destination, origin)]))
        return [{**w, "frac": round(1.0 - float(w["frac"]), 3), "km": round(dist_km * (1.0 - float(w["frac"])), 0)} for w in rev]

    o_meta = CITIES.get(origin, {"lat": 28.6139, "lon": 77.2090})
    d_meta = CITIES.get(destination, {"lat": 27.1767, "lon": 78.0081})
    o_lat, o_lon = float(o_meta["lat"]), float(o_meta["lon"])
    d_lat, d_lon = float(d_meta["lat"]), float(d_meta["lon"])
    waypoints: List[Dict[str, Any]] = []
    for idx, frac in enumerate([0.0, 0.25, 0.5, 0.75, 1.0]):
        label = (
            origin
            if idx == 0
            else (destination if idx == 4 else f"Interpolated Segment {idx} ({int(frac * 100)}%)")
        )
        waypoints.append(
            {
                "name": label,
                "lat": round(o_lat + (d_lat - o_lat) * frac, 4),
                "lon": round(o_lon + (d_lon - o_lon) * frac, 4),
                "frac": frac,
                "km": int(round(dist_km * frac)),
            }
        )
    return waypoints


def assess_route_segments(
    origin: str,
    destination: str,
    departure_offset_hours: int = 0,
    origin_weather_override: Dict[str, Any] | None = None,
    dest_weather_override: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Estimate segment-by-segment regional fog risk along a corridor.

    Strict transparency rule:
    - Only origin/destination endpoints may report observed/forecast city-level weather.
    - Intermediate waypoints NEVER fabricate measured visibility (`measured_visibility_m=None`)
      and are explicitly labeled `interpolated_regional_estimate`.
    """
    ow = origin_weather_override if origin_weather_override is not None else get_city_weather(origin)
    dw = dest_weather_override if dest_weather_override is not None else get_city_weather(destination)
    if ow.get("error") or dw.get("error"):
        return {"error": ow.get("error") or dw.get("error")}

    def _pick_hour(w: Dict[str, Any], offset: int) -> Dict[str, Any]:
        hourly = w.get("hourly") or []
        if offset > 0 and hourly:
            idx = min(int(offset), len(hourly) - 1)
            row = hourly[idx]
            temp = float(row.get("temperature_c") if row.get("temperature_c") is not None else w["temperature_c"])
            rh = float(row.get("humidity_pct") if row.get("humidity_pct") is not None else w["humidity_pct"])
            dew = float(row.get("dew_point_c") if row.get("dew_point_c") is not None else compute_dew_point_c(temp, rh))
            wind = float(row.get("wind_speed_kmh") if row.get("wind_speed_kmh") is not None else w["wind_speed_kmh"])
            pres = float(row.get("pressure_hpa") if row.get("pressure_hpa") is not None else w["pressure_hpa"])
            ts = str(row.get("time", w.get("observed_at", "")))
            try:
                dt = datetime.fromisoformat(ts)
                hr, mo = dt.hour, dt.month
            except Exception:
                hr = (int(w.get("hour_of_day", 6)) + offset) % 24
                mo = int(w.get("month", 1))
            return {
                "temperature_c": temp,
                "humidity_pct": rh,
                "dew_point_c": dew,
                "wind_speed_kmh": wind,
                "pressure_hpa": pres,
                "hour_of_day": hr,
                "month": mo,
                "timestamp": ts,
                "visibility_m": row.get("visibility_m"),
                "is_forecast": True,
            }
        return {
            "temperature_c": float(w["temperature_c"]),
            "humidity_pct": float(w["humidity_pct"]),
            "dew_point_c": float(w.get("dew_point_c", compute_dew_point_c(float(w["temperature_c"]), float(w["humidity_pct"])))),
            "wind_speed_kmh": float(w["wind_speed_kmh"]),
            "pressure_hpa": float(w["pressure_hpa"]),
            "hour_of_day": int(w.get("hour_of_day", 6)),
            "month": int(w.get("month", 1)),
            "timestamp": str(w.get("observed_at", "")),
            "visibility_m": w.get("visibility_m"),
            "is_forecast": False,
        }

    o_pt = _pick_hour(ow, departure_offset_hours)
    d_pt = _pick_hour(dw, departure_offset_hours)
    stats = _route_stats(origin, destination)
    waypoints = _get_corridor_waypoints(origin, destination, stats["distance_km"])

    segments: List[Dict[str, Any]] = []
    for idx, wp in enumerate(waypoints):
        f = float(wp["frac"])
        is_endpoint = idx == 0 or idx == len(waypoints) - 1
        t_c = o_pt["temperature_c"] * (1.0 - f) + d_pt["temperature_c"] * f
        rh = o_pt["humidity_pct"] * (1.0 - f) + d_pt["humidity_pct"] * f
        dew = min(o_pt["dew_point_c"] * (1.0 - f) + d_pt["dew_point_c"] * f, t_c)
        wind = o_pt["wind_speed_kmh"] * (1.0 - f) + d_pt["wind_speed_kmh"] * f
        pres = o_pt["pressure_hpa"] * (1.0 - f) + d_pt["pressure_hpa"] * f

        pred = predict_fog_risk(
            {
                "temperature_c": t_c,
                "dew_point_c": dew,
                "humidity_pct": rh,
                "wind_speed_kmh": wind,
                "pressure_hpa": pres,
                "hour_of_day": o_pt["hour_of_day"],
                "month": o_pt["month"],
            },
            city=wp["name"],
            measured_visibility_m=(
                o_pt["visibility_m"] if idx == 0 else (d_pt["visibility_m"] if idx == len(waypoints) - 1 else None)
            ),
            use_sagemaker_if_available=False,
        )
        risk_rank = RISK_RANK[pred["risk_level"]]
        elev_prob = pred["probabilities"]["HIGH RISK"] + pred["probabilities"]["SEVERE RISK"]
        seg_score = int(round(min(100.0, (risk_rank / 3.0) * 65.0 + elev_prob * 35.0)))
        data_basis = (
            ("endpoint_forecast" if o_pt["is_forecast"] else "endpoint_weather")
            if is_endpoint
            else "interpolated_regional_estimate"
        )
        segments.append(
            {
                "segment_index": idx + 1,
                "location": wp["name"],
                "km_marker": int(wp["km"]),
                "latitude": float(wp["lat"]),
                "longitude": float(wp["lon"]),
                "predicted_risk": pred["risk_level"],
                "risk_rank": risk_rank,
                "risk_score_0_100": seg_score,
                "confidence": pred["confidence"],
                "measured_visibility_m": pred["measured_visibility_m"] if is_endpoint else None,
                "timestamp": o_pt["timestamp"],
                "data_basis": data_basis,
                "explanation": pred["explanation_narrative"],
                "explanation_hi": pred.get("explanation_narrative_hi", ""),
            }
        )

    overall_score = int(round(sum(s["risk_score_0_100"] for s in segments) / max(len(segments), 1)))
    high_risk_segments = [s["location"] for s in segments if s["risk_rank"] >= 2]
    worst_seg = max(segments, key=lambda s: (s["risk_rank"], s["risk_score_0_100"]))

    return {
        "origin": ow.get("city", origin),
        "destination": dw.get("city", destination),
        "departure_offset_hours": int(departure_offset_hours),
        "distance_km": stats["distance_km"],
        "is_live": bool(ow.get("is_live") and dw.get("is_live")),
        "overall_route_risk_score": overall_score,
        "overall_risk_level": worst_seg["predicted_risk"],
        "high_risk_segments": high_risk_segments,
        "segments": segments,
        "segments_df": pd.DataFrame(segments),
        "disclaimer": (
            "Intermediate highway segments are regional interpolations between city-level weather "
            "points — NOT road-sensor visibility measurements. Never treat any route as guaranteed safe."
        ),
    }
