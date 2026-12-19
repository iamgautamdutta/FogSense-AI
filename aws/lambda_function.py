"""AWS Lambda backend handler for FogSense AI (API Gateway HTTP API v2 & REST v1).

Routes:
    GET  /health     -> Service health, model availability, AWS status
    POST /predict    -> Run ML fog risk prediction, persist to DynamoDB, evaluate alerts
    GET  /weather    -> Fetch weather for ?city=Delhi (Open-Meteo live or labeled demo)
    POST /assistant  -> Generate contextual safety advice via Amazon Bedrock (+ fallback)
    GET  /history    -> Query recent prediction history from DynamoDB (or demo store)
    GET  /alerts     -> Query recent alert history from DynamoDB (or demo store)
"""

from __future__ import annotations

import json
import time
import traceback
from typing import Any, Dict

from aws.cloudwatch_service import log_structured_event, put_cloudwatch_metric
from aws.session import get_aws_status
from config import get_settings
from ml.predict import predict_fog_risk
from services.alert_service import evaluate_and_dispatch_alert, list_alerts
from services.assistant_service import generate_assistant_reply
from services.history_service import list_predictions, save_prediction
from services.weather_service import get_city_weather

CORS_HEADERS = {
    "Content-Type": "application/json",
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Headers": "Content-Type,X-Api-Key,Authorization",
    "Access-Control-Allow-Methods": "GET,POST,OPTIONS",
}


def _response(status_code: int, body: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "statusCode": status_code,
        "headers": CORS_HEADERS,
        "body": json.dumps(body, default=str),
    }


def _parse_event(event: Dict[str, Any]) -> tuple[str, str, Dict[str, Any], Dict[str, Any]]:
    """Normalize HTTP method, path, query params, and JSON body across API GW v1/v2."""
    http_ctx = event.get("requestContext", {}).get("http", {})
    method = (http_ctx.get("method") or event.get("httpMethod") or "GET").upper()
    raw_path = http_ctx.get("path") or event.get("rawPath") or event.get("path") or "/"
    # Strip stage prefix if present (e.g., /prod/predict -> /predict)
    path = "/" + raw_path.strip("/")
    for known in ("/health", "/predict", "/weather", "/assistant", "/history", "/alerts"):
        if path.endswith(known):
            path = known
            break

    query = event.get("queryStringParameters") or {}
    body_raw = event.get("body")
    body: Dict[str, Any] = {}
    if isinstance(body_raw, dict):
        body = body_raw
    elif isinstance(body_raw, str) and body_raw.strip():
        body = json.loads(body_raw)
    return method, path, query, body


def lambda_handler(event: Dict[str, Any], context: Any = None) -> Dict[str, Any]:
    """AWS Lambda entrypoint for FogSense AI API Gateway endpoints."""
    start = time.perf_counter()
    try:
        method, path, query, body = _parse_event(event)
    except json.JSONDecodeError as exc:
        return _response(400, {"error": f"Invalid JSON request body: {exc}"})

    if method == "OPTIONS":
        return _response(200, {"ok": True})

    try:
        if method == "GET" and path == "/health":
            result = {
                "status": "ok",
                "service": "FogSense AI Lambda API",
                "aws": get_aws_status(),
            }
            return _response(200, result)

        if method == "POST" and path == "/predict":
            weather_input = body.get("inputs") or body
            required = ["temperature_c", "humidity_pct", "wind_speed_kmh", "pressure_hpa"]
            missing = [k for k in required if k not in weather_input]
            if missing:
                return _response(400, {"error": f"Missing required weather field(s): {missing}"})

            city = str(body.get("city", "Delhi"))
            measured_vis = body.get("measured_visibility_m")
            if measured_vis is not None:
                measured_vis = float(measured_vis)

            prediction = predict_fog_risk(
                weather_input=weather_input,
                city=city,
                measured_visibility_m=measured_vis,
            )
            prediction["data_source"] = str(body.get("data_source", "api_gateway"))

            if body.get("persist", True):
                save_prediction(prediction)

            alert_outcome = None
            if body.get("evaluate_alert", True):
                settings = get_settings()
                alert_outcome = evaluate_and_dispatch_alert(
                    prediction=prediction,
                    visibility_threshold_m=int(
                        body.get("visibility_threshold_m", settings.alert_visibility_threshold_m)
                    ),
                )

            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            log_structured_event(
                "prediction_completed",
                {
                    "city": city,
                    "risk_level": prediction["risk_level"],
                    "confidence": prediction["confidence"],
                    "latency_ms": latency_ms,
                },
            )
            put_cloudwatch_metric("PredictionCount", 1, dimensions={"RiskLevel": prediction["risk_level"]})
            put_cloudwatch_metric("PredictionLatencyMs", latency_ms, unit="Milliseconds")

            return _response(
                200,
                {
                    "prediction": prediction,
                    "alert": alert_outcome,
                    "latency_ms": latency_ms,
                },
            )

        if method == "GET" and path == "/weather":
            city = str(query.get("city", "Delhi"))
            weather = get_city_weather(city)
            return _response(200, weather)

        if method == "POST" and path == "/assistant":
            question = str(body.get("question", "")).strip()
            if not question:
                return _response(400, {"error": "Field 'question' is required."})
            city = str(body.get("city", "Delhi"))
            destination = body.get("destination")
            history = body.get("history") or []
            reply = generate_assistant_reply(
                question=question,
                city=city,
                destination=str(destination) if destination else None,
                conversation_history=history,
            )
            return _response(200, reply)

        if method == "GET" and path == "/history":
            city = query.get("city")
            limit = min(int(query.get("limit", 100)), 500)
            records = list_predictions(city=city, limit=limit)
            return _response(200, {"count": len(records), "items": records})

        if method == "GET" and path == "/alerts":
            limit = min(int(query.get("limit", 100)), 250)
            records = list_alerts(limit=limit)
            return _response(200, {"count": len(records), "items": records})

        return _response(404, {"error": f"Route not found: {method} {path}"})

    except Exception as exc:
        log_structured_event(
            "lambda_error",
            {"method": method, "path": path, "error": str(exc), "trace": traceback.format_exc()[-1000:]},
            level="ERROR",
        )
        put_cloudwatch_metric("LambdaErrors", 1, dimensions={"Path": path})
        return _response(500, {"error": "Internal server error", "detail": str(exc)})
