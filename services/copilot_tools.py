"""Reusable tool registry & deterministic dispatcher for the AI FogSense Copilot.

Implements all 10 domain tools so BOTH Amazon Bedrock and local Demo Mode
ground every single answer strictly in live/verified tool outputs:
  1. get_current_weather(city)
  2. predict_fog(city)
  3. get_hourly_forecast(city, hours)
  4. compare_city_risks(city1, city2)
  5. analyze_route(origin, destination, departure_time)
  6. get_historical_data(city)
  7. get_active_alerts(city)
  8. explain_prediction(city)
  9. get_model_performance()
 10. get_recommended_departure_window(origin, destination)
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from config import CITIES, RISK_RANK
from ml.benchmark import load_benchmark_report
from ml.predict import load_saved_metrics, predict_fog_risk
from services.alert_service import list_alerts
from services.forecast_service import forecast_fog_horizons
from services.history_service import list_predictions
from services.route_service import plan_corridor_trip
from services.weather_service import get_city_weather


def get_current_weather(city: str) -> Dict[str, Any]:
    """Tool 1: Fetch current weather snapshot for a city (live or labelled demo)."""
    w = get_city_weather(city)
    return {
        "city": w.get("city", city),
        "is_live": w.get("is_live", False),
        "source_label": w.get("source_label"),
        "observed_at": w.get("observed_at"),
        "temperature_c": w.get("temperature_c"),
        "dew_point_c": w.get("dew_point_c"),
        "humidity_pct": w.get("humidity_pct"),
        "wind_speed_kmh": w.get("wind_speed_kmh"),
        "pressure_hpa": w.get("pressure_hpa"),
        "visibility_m": w.get("visibility_m"),
        "condition": w.get("condition"),
        "error": w.get("error"),
    }


def predict_fog(city: str) -> Dict[str, Any]:
    """Tool 2: Run selected ML fog-severity model for a city's current conditions."""
    w = get_city_weather(city)
    if w.get("error"):
        return {"city": city, "error": w["error"]}
    p = predict_fog_risk(
        {
            "temperature_c": w["temperature_c"],
            "dew_point_c": w["dew_point_c"],
            "humidity_pct": w["humidity_pct"],
            "wind_speed_kmh": w["wind_speed_kmh"],
            "pressure_hpa": w["pressure_hpa"],
            "hour_of_day": w.get("hour_of_day", 6),
            "month": w.get("month", 1),
        },
        city=w["city"],
        measured_visibility_m=w.get("visibility_m"),
        use_sagemaker_if_available=False,
    )
    return {
        "city": p["city"],
        "risk_level": p["risk_level"],
        "effective_safety_risk": p["effective_safety_risk"],
        "confidence": p["confidence"],
        "measured_visibility_m": p["measured_visibility_m"],
        "selected_model_name": p.get("selected_model_name"),
        "explanation_method": p.get("explanation_method"),
        "explanation_narrative": p.get("explanation_narrative"),
        "is_live_weather": w.get("is_live", False),
        "observed_at": w.get("observed_at"),
    }


def get_hourly_forecast(city: str, hours: int = 24) -> Dict[str, Any]:
    """Tool 3: Forecast fog risk across horizons up to `hours` ahead (supports up to 24h)."""
    horizons = [h for h in [0, 1, 3, 6, 12, 24] if h <= max(hours, 1)]
    fc = forecast_fog_horizons(city, horizons=horizons)
    return {
        "city": fc.get("city", city),
        "is_live": fc.get("is_live", False),
        "source_label": fc.get("source_label"),
        "observed_at": fc.get("observed_at"),
        "trend": fc.get("trend"),
        "peak_future_risk": fc.get("peak_future_risk"),
        "peak_future_horizon": fc.get("peak_future_horizon"),
        "points": [
            {
                "horizon": pt["horizon_label"],
                "time": pt["timestamp"],
                "risk": pt["predicted_risk"],
                "confidence_pct": round(pt["confidence"] * 100.0, 1),
                "temp_c": pt["temperature_c"],
                "rh_pct": pt["humidity_pct"],
                "kind": pt["data_kind"],
            }
            for pt in fc.get("points", [])
        ],
        "error": fc.get("error"),
    }


def compare_city_risks(city1: str, city2: str) -> Dict[str, Any]:
    """Tool 4: Compare current fog risk and weather side-by-side for two cities."""
    p1 = predict_fog(city1)
    p2 = predict_fog(city2)
    higher = city1
    if not p1.get("error") and not p2.get("error"):
        r1 = RISK_RANK.get(p1["risk_level"], 0)
        r2 = RISK_RANK.get(p2["risk_level"], 0)
        higher = city1 if r1 >= r2 else city2
    return {"city1": p1, "city2": p2, "higher_risk_city": higher}


def get_highest_risk_city() -> Dict[str, Any]:
    """Helper used by Copilot when user asks which city currently has highest fog risk."""
    rows = []
    for city in CITIES.keys():
        pr = predict_fog(city)
        if not pr.get("error"):
            rows.append(pr)
    rows.sort(key=lambda r: (RISK_RANK.get(r["risk_level"], 0), r["confidence"]), reverse=True)
    return {"top_city": rows[0] if rows else None, "ranked": rows[:5]}


def analyze_route(origin: str, destination: str, departure_time: Optional[str] = None) -> Dict[str, Any]:
    """Tool 5: Analyze corridor fog risk between origin and destination."""
    plan = plan_corridor_trip(origin, destination)
    if plan.get("error"):
        return {"error": plan["error"]}
    return {
        "origin": plan["origin"],
        "destination": plan["destination"],
        "distance_km": plan["distance_km"],
        "current_corridor_risk": plan["current_corridor_risk"],
        "best_window": plan["best_window"],
        "best_window_risk": plan["best_window_risk"],
        "base_hours": plan["base_hours"],
        "estimated_caution_hours": plan["estimated_caution_hours"],
        "high_risk_hours_24h": plan["high_risk_hours"],
        "source_label": plan["source_label"],
        "requested_departure": departure_time or "Now",
        "caveat": "City-level forecast estimate only; not road-segment visibility.",
    }


def get_historical_data(city: str = "All Cities") -> Dict[str, Any]:
    """Tool 6: Summarize recent prediction history from DynamoDB or local store."""
    recs = list_predictions(city=None if city == "All Cities" else city, limit=50)
    if not recs:
        return {"city": city, "count": 0, "summary": "No stored predictions found."}
    high_sev = sum(1 for r in recs if r.get("risk_level") in {"HIGH RISK", "SEVERE RISK"})
    return {
        "city": city,
        "count": len(recs),
        "high_severe_count": high_sev,
        "high_severe_pct": round(high_sev / len(recs) * 100.0, 1),
        "latest_timestamp": recs[0].get("timestamp"),
        "storage_backend": recs[0].get("storage_backend", "unknown"),
    }


def get_active_alerts(city: Optional[str] = None) -> Dict[str, Any]:
    """Tool 7: Retrieve latest fog alerts from DynamoDB or local alert log."""
    alerts = list_alerts(limit=25)
    if city:
        filtered = [a for a in alerts if str(a.get("city", "")).lower() == city.lower()]
    else:
        filtered = alerts
    return {
        "count": len(filtered),
        "latest_alerts": [
            {
                "city": a.get("city"),
                "severity": a.get("severity"),
                "risk_level": a.get("risk_level"),
                "timestamp": a.get("timestamp"),
                "reason": a.get("reason"),
                "delivered_via_sns": a.get("delivered_via_sns", False),
            }
            for a in filtered[:5]
        ],
    }


def explain_prediction(city: str) -> Dict[str, Any]:
    """Tool 8: Return SHAP/local feature attributions explaining a city's fog risk."""
    w = get_city_weather(city)
    if w.get("error"):
        return {"city": city, "error": w["error"]}
    p = predict_fog_risk(
        {
            "temperature_c": w["temperature_c"],
            "dew_point_c": w["dew_point_c"],
            "humidity_pct": w["humidity_pct"],
            "wind_speed_kmh": w["wind_speed_kmh"],
            "pressure_hpa": w["pressure_hpa"],
            "hour_of_day": w.get("hour_of_day", 6),
            "month": w.get("month", 1),
        },
        city=w["city"],
        measured_visibility_m=w.get("visibility_m"),
        use_sagemaker_if_available=False,
    )
    return {
        "city": p["city"],
        "risk_level": p["risk_level"],
        "method": p.get("explanation_method"),
        "narrative": p.get("explanation_narrative"),
        "top_factors": p.get("factor_explanations", [])[:4],
        "disclaimer": p.get("explanation_disclaimer"),
    }


def get_model_performance() -> Dict[str, Any]:
    """Tool 9: Retrieve selected model metrics and multi-model benchmark summary."""
    metrics = load_saved_metrics() or {}
    bench = load_benchmark_report()
    return {
        "selected_model": metrics.get("metadata", {}).get("model_name", "Random Forest"),
        "model_version": metrics.get("metadata", {}).get("model_version"),
        "accuracy": metrics.get("accuracy"),
        "macro_f1": metrics.get("macro_f1"),
        "high_recall": metrics.get("high_recall"),
        "severe_recall": metrics.get("severe_recall"),
        "dangerous_fnr": metrics.get("dangerous_fnr"),
        "within_one_tier_accuracy": metrics.get("within_one_tier_accuracy"),
        "models_compared": [r["model_name"] for r in bench.get("leaderboard", [])] if bench else [],
        "data_note": "Synthetic physics-based dataset; not field-validated real-world accuracy.",
    }


def get_historical_weather(city: Optional[str] = None) -> Dict[str, Any]:
    """Tool alias matching prompt interface: return historical weather/prediction logs."""
    return get_historical_data(city)


def get_recommended_departure_window(origin: str, destination: str) -> Dict[str, Any]:
    """Tool 10: Return the lowest-risk 3-hour departure window for a corridor."""
    return analyze_route(origin, destination)


TOOL_REGISTRY: Dict[str, Callable[..., Dict[str, Any]]] = {
    "get_current_weather": get_current_weather,
    "predict_fog": predict_fog,
    "get_hourly_forecast": get_hourly_forecast,
    "compare_city_risks": compare_city_risks,
    "analyze_route": analyze_route,
    "get_historical_data": get_historical_data,
    "get_active_alerts": get_active_alerts,
    "explain_prediction": explain_prediction,
    "get_model_performance": get_model_performance,
    "get_recommended_departure_window": get_recommended_departure_window,
}

TOOL_ALIASES: Dict[str, Callable[..., Dict[str, Any]]] = {
    "get_historical_weather": get_historical_weather,
}


def _extract_cities(text: str, default_origin: str, default_dest: Optional[str]) -> Tuple[str, Optional[str]]:
    lower = text.lower()
    found = [c for c in CITIES.keys() if c.lower() in lower]
    if len(found) >= 2:
        return found[0], found[1]
    if len(found) == 1:
        return found[0], default_dest if (default_dest and default_dest != found[0]) else None
    return default_origin, default_dest


def dispatch_copilot_tools(
    question: str,
    default_city: str = "Delhi",
    default_destination: Optional[str] = None,
) -> Tuple[List[str], Dict[str, Any]]:
    """Select and execute the exact relevant tools for a user's question."""
    q = question.lower()
    city1, city2 = _extract_cities(question, default_city, default_destination)
    tools_used: List[str] = []
    outputs: Dict[str, Any] = {}

    def call(name: str, fn: Callable[..., Dict[str, Any]], *args, **kwargs) -> None:
        tools_used.append(name)
        try:
            outputs[name] = fn(*args, **kwargs)
        except Exception as exc:
            outputs[name] = {"error": str(exc)}

    if any(k in q for k in ("highest", "worst", "most foggy", "which city")):
        call("predict_fog", get_highest_risk_city)

    if any(k in q for k in ("next", "hour", "forecast", "later", "tonight", "morning", "tomorrow", "6 hour", "12 hour", "24 hour", "increasing")):
        hrs_match = re.search(r"(\d+)\s*h", q)
        hrs = int(hrs_match.group(1)) if hrs_match else 24
        hrs = max(1, min(24, hrs))
        call("get_hourly_forecast", get_hourly_forecast, city1, hrs)

    if any(k in q for k in ("compare", "vs", "versus", "better")) and city2:
        call("compare_city_risks", compare_city_risks, city1, city2)

    if any(k in q for k in ("route", "travel", "safe to go", "drive", "departure", "window", "leave", "when should")) and city2:
        call("get_recommended_departure_window", get_recommended_departure_window, city1, city2)

    if any(k in q for k in ("why", "explain", "factor", "driver", "shap", "contributing")):
        call("explain_prediction", explain_prediction, city1)

    if any(k in q for k in ("alert", "warning", "notification", "sentinel")):
        call("get_active_alerts", get_active_alerts, None if "all" in q else city1)

    if any(k in q for k in ("history", "historical", "trend", "past", "week")):
        call("get_historical_data", get_historical_data, city1)

    if any(k in q for k in ("model", "accuracy", "f1", "benchmark", "xgboost", "random forest", "performance")):
        call("get_model_performance", get_model_performance)

    # Always ground with current weather + fog prediction if no specialized tools matched
    if not tools_used or ("get_current_weather" not in tools_used and any(k in q for k in ("weather", "current", "now", "humidity", "temp", "wind", "visibility"))):
        call("get_current_weather", get_current_weather, city1)
    if "predict_fog" not in tools_used and "compare_city_risks" not in tools_used and "get_recommended_departure_window" not in tools_used:
        call("predict_fog", predict_fog, city1)

    return tools_used, outputs


def format_tool_context(outputs: Dict[str, Any]) -> str:
    """Serialize executed tool outputs compactly for Amazon Bedrock grounding."""
    return json.dumps(outputs, indent=2, default=str)[:4800]
