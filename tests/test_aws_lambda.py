"""Automated tests for AWS Lambda handler routing & validation."""

from __future__ import annotations

import json
from unittest.mock import patch

from aws.lambda_function import lambda_handler


def test_lambda_health_endpoint():
    event = {"requestContext": {"http": {"method": "GET", "path": "/prod/health"}}}
    resp = lambda_handler(event)
    assert resp["statusCode"] == 200
    body = json.loads(resp["body"])
    assert body["status"] == "ok"
    assert "aws" in body


def test_lambda_predict_validation_and_success(tmp_path, monkeypatch):
    from services import alert_service, history_service

    monkeypatch.setattr(history_service, "LOCAL_HISTORY_PATH", tmp_path / "hist.json")
    monkeypatch.setattr(alert_service, "LOCAL_ALERTS_PATH", tmp_path / "alerts.json")
    monkeypatch.setattr(history_service, "has_aws_credentials", lambda: False)
    monkeypatch.setattr(alert_service, "has_aws_credentials", lambda: False)

    # Missing fields -> 400
    bad_event = {
        "requestContext": {"http": {"method": "POST", "path": "/predict"}},
        "body": json.dumps({"city": "Delhi", "temperature_c": 10.0}),
    }
    bad_resp = lambda_handler(bad_event)
    assert bad_resp["statusCode"] == 400

    # Valid payload -> 200
    ok_event = {
        "requestContext": {"http": {"method": "POST", "path": "/predict"}},
        "body": json.dumps(
            {
                "city": "Delhi",
                "inputs": {
                    "temperature_c": 8.0,
                    "humidity_pct": 94.0,
                    "wind_speed_kmh": 2.5,
                    "pressure_hpa": 1019.0,
                    "hour_of_day": 5,
                    "month": 1,
                },
                "measured_visibility_m": 250,
            }
        ),
    }
    ok_resp = lambda_handler(ok_event)
    assert ok_resp["statusCode"] == 200
    body = json.loads(ok_resp["body"])
    assert body["prediction"]["visibility_used_in_model"] is False
    assert body["prediction"]["risk_level"] in {"LOW RISK", "MODERATE RISK", "HIGH RISK", "SEVERE RISK"}
    assert "latency_ms" in body


def test_lambda_weather_and_options_and_404():
    opt = lambda_handler({"httpMethod": "OPTIONS", "path": "/predict"})
    assert opt["statusCode"] == 200

    with patch("services.weather_service._fetch_open_meteo", side_effect=RuntimeError("offline")):
        w = lambda_handler({"httpMethod": "GET", "path": "/weather", "queryStringParameters": {"city": "Agra"}})
    assert w["statusCode"] == 200
    assert json.loads(w["body"])["city"] == "Agra"

    nf = lambda_handler({"httpMethod": "GET", "path": "/does-not-exist"})
    assert nf["statusCode"] == 404
