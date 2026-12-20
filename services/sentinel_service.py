"""FogSense Sentinel — Proactive Automated Winter Fog Early Warning Engine.

Architecture:
    Open-Meteo API -> EventBridge Schedule -> AWS Lambda -> ML Fog Prediction
    -> DynamoDB (history & deduplication) -> Alert Decision Engine -> Amazon SNS -> Email

Detects BOTH:
  - Current HIGH / SEVERE fog risk or visibility below threshold
  - Proactive RISING fog trajectories (e.g., LOW/MODERATE now -> HIGH/SEVERE within 6h)
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from config import CITIES, RISK_RANK, get_settings
from services.alert_service import evaluate_and_dispatch_alert
from services.forecast_service import forecast_fog_horizons
from services.history_service import save_prediction

logger = logging.getLogger(__name__)


def assess_city_sentinel(
    city: str,
    visibility_threshold_m: Optional[int] = None,
    cooldown_minutes: Optional[int] = None,
    persist_prediction: bool = True,
) -> Dict[str, Any]:
    """Run one proactive Sentinel assessment cycle for a single city."""
    settings = get_settings()
    vis_thr = int(visibility_threshold_m if visibility_threshold_m is not None else settings.alert_visibility_threshold_m)
    cooldown = int(cooldown_minutes if cooldown_minutes is not None else settings.alert_cooldown_minutes)

    fc = forecast_fog_horizons(city, horizons=[0, 1, 3, 6, 12])
    if fc.get("error") or not fc.get("points"):
        return {
            "city": city,
            "ok": False,
            "error": fc.get("error", "No forecast points available"),
        }

    cur = fc["points"][0]
    future_peak_risk = fc.get("peak_future_risk") or cur["predicted_risk"]
    future_peak_horizon = fc.get("peak_future_horizon") or "Current"
    rising_to_danger = bool(
        fc.get("increasing_risk") and RISK_RANK.get(future_peak_risk, 0) >= 2
    )

    # Effective Sentinel risk checks current + upcoming 6h deterioration
    eval_risk = cur["predicted_risk"]
    trigger_context = "Current conditions"
    if rising_to_danger and RISK_RANK.get(future_peak_risk, 0) > RISK_RANK.get(cur["predicted_risk"], 0):
        eval_risk = future_peak_risk
        trigger_context = (
            f"Proactive Sentinel Warning: risk forecast rising from {cur['predicted_risk']} "
            f"now to {future_peak_risk} by {future_peak_horizon}."
        )

    prediction_payload = {
        "city": fc["city"],
        "risk_level": eval_risk,
        "effective_safety_risk": eval_risk,
        "confidence": cur["confidence"],
        "measured_visibility_m": cur.get("weather_visibility_m"),
        "inputs": {
            "temperature_c": cur["temperature_c"],
            "dew_point_c": cur["dew_point_c"],
            "humidity_pct": cur["humidity_pct"],
            "wind_speed_kmh": cur["wind_speed_kmh"],
            "pressure_hpa": cur["pressure_hpa"],
        },
        "inference_backend": cur.get("selected_model_name", "local_model"),
        "model_version": cur.get("model_version", "v2"),
        "data_source": "sentinel_live" if fc["is_live"] else "sentinel_demo_sample",
        "forecast_window": f"Current → {future_peak_horizon}",
        "safety_guideline": (
            f"{trigger_context} Check official IMD & expressway advisories before departing. "
            "Reduce speed, use low beams/fog lamps, and keep extra following distance."
        ),
    }

    if persist_prediction:
        try:
            save_prediction(prediction_payload)
        except Exception as exc:
            logger.debug("Sentinel prediction persistence skipped: %s", exc)

    alert_outcome = evaluate_and_dispatch_alert(
        prediction=prediction_payload,
        visibility_threshold_m=vis_thr,
        cooldown_minutes=cooldown,
    )

    return {
        "city": fc["city"],
        "ok": True,
        "is_live": fc["is_live"],
        "source_label": fc["source_label"],
        "current_risk": cur["predicted_risk"],
        "peak_future_risk": future_peak_risk,
        "peak_future_horizon": future_peak_horizon,
        "trend": fc["trend"],
        "rising_to_danger": rising_to_danger,
        "measured_visibility_m": cur.get("weather_visibility_m"),
        "alert_triggered": bool(alert_outcome.get("triggered")),
        "alert_deduplicated": bool(alert_outcome.get("deduplicated")),
        "sns_delivered": bool(alert_outcome.get("delivered")),
        "reason": trigger_context if rising_to_danger else alert_outcome.get("reason", ""),
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def run_sentinel_scan(
    cities: Optional[List[str]] = None,
    visibility_threshold_m: Optional[int] = None,
    cooldown_minutes: Optional[int] = None,
    persist_predictions: bool = True,
) -> Dict[str, Any]:
    """Scan all configured North India cities proactively and dispatch deduplicated alerts."""
    target_cities = cities if cities is not None else list(CITIES.keys())
    started = datetime.now(timezone.utc).isoformat()
    results = [
        assess_city_sentinel(
            city=c,
            visibility_threshold_m=visibility_threshold_m,
            cooldown_minutes=cooldown_minutes,
            persist_prediction=persist_predictions,
        )
        for c in target_cities
    ]

    ok_rows = [r for r in results if r.get("ok")]
    triggered = sum(1 for r in ok_rows if r.get("alert_triggered") and not r.get("alert_deduplicated"))
    deduped = sum(1 for r in ok_rows if r.get("alert_deduplicated"))
    sns_sent = sum(1 for r in ok_rows if r.get("sns_delivered"))
    rising = sum(1 for r in ok_rows if r.get("rising_to_danger"))

    return {
        "started_at_utc": started,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "cities_scanned": len(target_cities),
        "cities_succeeded": len(ok_rows),
        "rising_danger_count": rising,
        "alerts_triggered": triggered,
        "alerts_deduplicated": deduped,
        "sns_confirmed_sent": sns_sent,
        "results": results,
    }
