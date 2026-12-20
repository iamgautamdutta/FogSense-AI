"""Multi-horizon fog severity forecasting service (Current, +1h, +3h, +6h, +12h, +24h).

Feeds Open-Meteo hourly forecast weather inputs through the selected ML pipeline.
Clearly separates OBSERVED current weather from FORECAST future weather inputs.
Tracks prediction errors only when actual observed visibility/risk arrives.
Never claims forecasting accuracy without temporal validation.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from config import DATA_DIR, RISK_RANK
from ml.predict import predict_fog_risk
from ml.preprocessing import classify_visibility_band, compute_dew_point_c
from services.weather_service import get_city_weather

DEFAULT_HORIZONS: List[int] = [0, 1, 3, 6, 12, 24]
FORECAST_LOG_PATH = DATA_DIR / "local_forecast_log.json"


def _age_minutes(iso_ts: Optional[str]) -> Optional[float]:
    if not iso_ts:
        return None
    try:
        dt = datetime.fromisoformat(str(iso_ts).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return round(max(0.0, (datetime.now(timezone.utc) - dt).total_seconds() / 60.0), 1)
    except Exception:
        return None


def _parse_hour_index(weather: Dict[str, Any]) -> int:
    """Find index in hourly array nearest to the current observation hour."""
    hourly = weather.get("hourly") or []
    if not hourly or not weather.get("is_live"):
        return 0
    obs = str(weather.get("observed_at", ""))[:13]
    for i, row in enumerate(hourly):
        if str(row.get("time", ""))[:13] == obs:
            return i
    return 0


def forecast_fog_horizons(
    city: str,
    horizons: Optional[List[int]] = None,
    weather_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate fog severity forecasts across requested hour offsets using the selected ML model."""
    offsets = horizons if horizons is not None else DEFAULT_HORIZONS
    weather = weather_override if weather_override is not None else get_city_weather(city)
    if weather.get("error"):
        return {
            "city": city,
            "error": weather["error"],
            "is_live": False,
            "points": [],
        }

    hourly = weather.get("hourly") or []
    base_idx = _parse_hour_index(weather)
    points: List[Dict[str, Any]] = []
    missing_fields_count = 0

    for h in offsets:
        if h == 0:
            temp_c = float(weather["temperature_c"])
            rh = float(weather["humidity_pct"])
            dew_c = float(weather.get("dew_point_c", compute_dew_point_c(temp_c, rh)))
            wind = float(weather["wind_speed_kmh"])
            pres = float(weather["pressure_hpa"])
            obs_vis = weather.get("visibility_m")
            ts_str = str(weather.get("observed_at", ""))
            hour = int(weather.get("hour_of_day", 6))
            month = int(weather.get("month", 1))
            data_kind = "observed_live" if weather.get("is_live") else "demo_sample"
            horizon_label = "Current"
        else:
            target_idx = base_idx + int(h)
            if not hourly or target_idx >= len(hourly):
                missing_fields_count += 1
                continue
            row = hourly[target_idx]
            if row.get("temperature_c") is None or row.get("humidity_pct") is None:
                missing_fields_count += 1
                continue
            temp_c = float(row["temperature_c"])
            rh = float(row["humidity_pct"])
            dew_c = float(row["dew_point_c"]) if row.get("dew_point_c") is not None else compute_dew_point_c(temp_c, rh)
            wind = float(row["wind_speed_kmh"]) if row.get("wind_speed_kmh") is not None else float(weather["wind_speed_kmh"])
            pres = float(row["pressure_hpa"]) if row.get("pressure_hpa") is not None else float(weather["pressure_hpa"])
            obs_vis = row.get("visibility_m")
            ts_str = str(row.get("time", ""))
            try:
                dt = datetime.fromisoformat(ts_str)
                hour = dt.hour
                month = dt.month
            except Exception:
                hour = (int(weather.get("hour_of_day", 6)) + int(h)) % 24
                month = int(weather.get("month", 1))
            data_kind = "forecast_open_meteo" if weather.get("is_live") else "demo_sample_forecast"
            horizon_label = f"+{h}h"

        pred = predict_fog_risk(
            {
                "temperature_c": temp_c,
                "dew_point_c": dew_c,
                "humidity_pct": rh,
                "wind_speed_kmh": wind,
                "pressure_hpa": pres,
                "hour_of_day": hour,
                "month": month,
            },
            city=weather["city"],
            measured_visibility_m=float(obs_vis) if obs_vis is not None else None,
            use_sagemaker_if_available=False,
        )

        points.append(
            {
                "horizon_hours": int(h),
                "horizon_label": horizon_label,
                "timestamp": ts_str,
                "data_kind": data_kind,
                "is_forecast": h > 0,
                "temperature_c": round(temp_c, 1),
                "dew_point_c": round(dew_c, 1),
                "humidity_pct": round(rh, 1),
                "wind_speed_kmh": round(wind, 1),
                "pressure_hpa": round(pres, 1),
                "weather_visibility_m": round(float(obs_vis), 0) if obs_vis is not None else None,
                "predicted_risk": pred["risk_level"],
                "risk_rank": RISK_RANK[pred["risk_level"]],
                "confidence": pred["confidence"],
                "probabilities": pred["probabilities"],
                "elevated_prob_pct": round(
                    (pred["probabilities"]["HIGH RISK"] + pred["probabilities"]["SEVERE RISK"]) * 100.0, 1
                ),
                "selected_model_name": pred.get("selected_model_name", "unknown"),
                "model_version": pred.get("model_version", "unknown"),
                "top_factors": [f.get("label") for f in pred.get("factor_explanations", [])[:3]],
                "explanation_narrative": pred.get("explanation_narrative", ""),
                "explanation_narrative_hi": pred.get("explanation_narrative_hi", ""),
            }
        )

    # Detect increasing risk trajectory (crucial for FogSense Sentinel!)
    trend = "insufficient_data"
    peak_risk = None
    peak_horizon = None
    increasing_risk = False
    if points:
        cur_rank = points[0]["risk_rank"]
        future = [p for p in points if p["horizon_hours"] > 0]
        if future:
            best_peak = max(future, key=lambda p: (p["risk_rank"], p["elevated_prob_pct"]))
            peak_risk = best_peak["predicted_risk"]
            peak_horizon = best_peak["horizon_label"]
            if best_peak["risk_rank"] > cur_rank:
                trend = "worsening"
                increasing_risk = True
            elif best_peak["risk_rank"] < cur_rank:
                trend = "improving"
            else:
                trend = "steady"
        else:
            trend = "steady"
            peak_risk = points[0]["predicted_risk"]
            peak_horizon = "Current"

    return {
        "city": weather["city"],
        "is_live": bool(weather.get("is_live")),
        "source_label": weather.get("source_label", "Unknown"),
        "observed_at": weather.get("observed_at"),
        "fetched_at": weather.get("fetched_at"),
        "data_age_minutes": _age_minutes(weather.get("fetched_at")),
        "missing_horizons": missing_fields_count,
        "points": points,
        "forecast_df": pd.DataFrame(points) if points else pd.DataFrame(),
        "trend": trend,
        "increasing_risk": increasing_risk,
        "peak_future_risk": peak_risk,
        "peak_future_horizon": peak_horizon,
        "model_note": "Forecast probabilities reflect model output on Open-Meteo forecast weather inputs; not field-validated accuracy.",
    }


def _read_forecast_log(path: Optional[Path] = None) -> List[Dict[str, Any]]:
    target = path if path is not None else FORECAST_LOG_PATH
    if not target.exists():
        return []
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _write_forecast_log(records: List[Dict[str, Any]], path: Optional[Path] = None) -> None:
    target = path if path is not None else FORECAST_LOG_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(records[-500:], indent=2, default=str), encoding="utf-8")


def record_forecast_snapshot(
    forecast_result: Dict[str, Any],
    path: Optional[Path] = None,
) -> int:
    """Persist future forecast points for later error verification against real observations."""
    points = forecast_result.get("points") or []
    city = str(forecast_result.get("city", ""))
    issued_at = str(forecast_result.get("fetched_at") or datetime.now(timezone.utc).isoformat())
    records = _read_forecast_log(path)
    added = 0
    for pt in points:
        if not pt.get("is_forecast"):
            continue
        records.append(
            {
                "city": city,
                "issued_at_utc": issued_at,
                "target_timestamp": str(pt.get("timestamp", "")),
                "horizon_hours": int(pt.get("horizon_hours", 0)),
                "predicted_risk": str(pt.get("predicted_risk", "")),
                "predicted_rank": int(pt.get("risk_rank", 0)),
                "confidence": float(pt.get("confidence", 0.0)),
                "model_version": str(pt.get("model_version", "unknown")),
                "data_kind": str(pt.get("data_kind", "")),
                "observed_risk": None,
                "observed_visibility_m": None,
                "exact_match": None,
                "tier_error": None,
                "dangerous_missed": None,
            }
        )
        added += 1
    if added > 0:
        _write_forecast_log(records, path)
    return added


def evaluate_forecast_errors(
    city: str,
    observed_timestamp: str,
    observed_visibility_m: float,
    path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Match stored forecasts (same city & hour) against a REAL observed visibility reading."""
    records = _read_forecast_log(path)
    target_key = str(observed_timestamp)[:13]
    actual_risk = classify_visibility_band(float(observed_visibility_m))
    actual_rank = RISK_RANK[actual_risk]
    matched = 0
    for rec in records:
        if rec.get("city") != city or rec.get("observed_risk") is not None:
            continue
        if str(rec.get("target_timestamp", ""))[:13] != target_key:
            continue
        pred_rank = int(rec.get("predicted_rank", 0))
        rec["observed_risk"] = actual_risk
        rec["observed_visibility_m"] = round(float(observed_visibility_m), 1)
        rec["exact_match"] = pred_rank == actual_rank
        rec["tier_error"] = abs(pred_rank - actual_rank)
        rec["dangerous_missed"] = actual_rank >= 2 and pred_rank <= 1
        matched += 1
    if matched > 0:
        _write_forecast_log(records, path)

    evaluated = [r for r in records if r.get("observed_risk") is not None]
    if not evaluated:
        return {
            "matched_now": matched,
            "total_evaluated": 0,
            "exact_match_rate": None,
            "mean_tier_error": None,
            "dangerous_missed_count": 0,
            "note": "No matched real observations yet; forecast accuracy cannot be reported.",
        }
    return {
        "matched_now": matched,
        "total_evaluated": len(evaluated),
        "exact_match_rate": round(sum(1 for r in evaluated if r["exact_match"]) / len(evaluated), 4),
        "mean_tier_error": round(sum(int(r["tier_error"]) for r in evaluated) / len(evaluated), 3),
        "dangerous_missed_count": sum(1 for r in evaluated if r["dangerous_missed"]),
        "note": "Computed strictly against recorded real observed visibility readings.",
    }
