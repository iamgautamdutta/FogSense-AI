"""Tests for FogSense AI Phase 2-10 enhancements."""

from __future__ import annotations

import json
from unittest.mock import patch

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from aws import sentinel_lambda
from ml.benchmark import build_candidate_models, load_benchmark_report
from ml.explain import compute_global_shap_summary, explain_with_shap
from ml.predict import predict_fog_risk
from ml.preprocessing import ENGINEERED_FEATURES, assert_no_leakage
from services import (
    alert_service,
    assistant_service,
    copilot_tools,
    forecast_service,
    history_service,
    monitoring_service,
    route_service,
    sentinel_service,
    weather_service,
)


def test_benchmark_includes_six_models_and_saved_report_valid():
    candidates = build_candidate_models()
    expected = {"Logistic Regression", "Random Forest", "Gradient Boosting", "Decision Tree", "SVM (RBF)", "XGBoost"}
    assert expected.issubset(set(candidates.keys()))

    report = load_benchmark_report()
    assert report is not None
    assert report["leakage_audit_passed"] is True
    assert len(report["leaderboard"]) >= 6
    # Winner is rank #1 by safety-first selection_score
    top = report["leaderboard"][0]
    assert top["model_name"] == report["selected_model"]
    assert all(top["selection_score"] >= r["selection_score"] for r in report["leaderboard"])
    assert "high_recall" in top and "severe_recall" in top and "dangerous_fnr" in top


def test_shap_tree_explainer_and_graceful_fallback():
    rows = []
    for i in range(40):
        rows.append(
            {
                "temperature_c": 6.0 + (i % 4) * 4.0,
                "dew_point_c": 5.5 + (i % 4) * 2.0,
                "humidity_pct": 95.0 - (i % 4) * 14.0,
                "wind_speed_kmh": 1.5 + (i % 4) * 3.5,
                "pressure_hpa": 1019.0 - (i % 4),
                "dew_point_depression_c": 0.5 + (i % 4) * 2.0,
                "stagnation_index": 0.8 - (i % 4) * 0.15,
                "vapour_pressure_deficit_hpa": 0.4 + (i % 4) * 1.6,
                "pressure_anomaly_hpa": 4.0 - (i % 4),
                "cooling_window": 1.0 if i % 2 == 0 else 0.0,
                "hour_sin": 0.5,
                "hour_cos": -0.5,
                "winter_peak": 1.0,
            }
        )
    X = pd.DataFrame(rows)[ENGINEERED_FEATURES]
    assert_no_leakage(list(X.columns))
    y = [3, 2, 1, 0] * 10
    rf = RandomForestClassifier(n_estimators=15, random_state=42).fit(X, y)
    medians = {c: float(X[c].median()) for c in X.columns}

    ex = explain_with_shap(rf, X.iloc[[0]], medians, predicted_class_idx=3, top_k=4)
    assert ex["shap_available"] is True
    assert ex["method"] == "shap_tree_explainer"
    assert len(ex["factors"]) > 0
    assert ex["narrative"]

    glob = compute_global_shap_summary(rf, X.iloc[:12], ENGINEERED_FEATURES)
    assert glob["available"] is True
    assert len(glob["importances"]) == len(ENGINEERED_FEATURES)

    # Prediction service returns explanation metadata even on SVM (RBF) fallback
    pred = predict_fog_risk(
        {"temperature_c": 7.0, "humidity_pct": 96.0, "wind_speed_kmh": 1.5, "pressure_hpa": 1020.0, "hour_of_day": 5, "month": 1},
        city="Agra",
    )
    assert pred["explanation_method"] in {"shap_tree_explainer", "local_perturbation_fallback"}
    assert pred["explanation_narrative"]


def test_multi_horizon_forecasting_and_missing_data():
    weather_service._LAST_NETWORK_FAILURE_TS = 0.0
    with patch("services.weather_service._fetch_open_meteo", side_effect=RuntimeError("offline")):
        fc = forecast_service.forecast_fog_horizons("Delhi", horizons=[0, 1, 3, 6, 12])
    weather_service._LAST_NETWORK_FAILURE_TS = 0.0

    assert fc["city"] == "Delhi"
    assert len(fc["points"]) == 5
    assert [p["horizon_label"] for p in fc["points"]] == ["Current", "+1h", "+3h", "+6h", "+12h"]
    assert fc["points"][0]["is_forecast"] is False
    assert fc["points"][1]["is_forecast"] is True
    assert fc["trend"] in {"worsening", "improving", "steady"}

    # Missing hourly array handled gracefully
    sparse = {
        "city": "Delhi",
        "is_live": False,
        "temperature_c": 10.0,
        "humidity_pct": 85.0,
        "wind_speed_kmh": 4.0,
        "pressure_hpa": 1018.0,
        "hour_of_day": 6,
        "month": 1,
        "hourly": [],
    }
    fc_sparse = forecast_service.forecast_fog_horizons("Delhi", horizons=[0, 3, 6], weather_override=sparse)
    assert len(fc_sparse["points"]) == 1
    assert fc_sparse["missing_horizons"] == 2


def test_copilot_ten_tools_and_grounded_router(monkeypatch):
    expected_tools = {
        "get_current_weather",
        "predict_fog",
        "get_hourly_forecast",
        "compare_city_risks",
        "analyze_route",
        "get_historical_data",
        "get_active_alerts",
        "explain_prediction",
        "get_model_performance",
        "get_recommended_departure_window",
    }
    assert expected_tools == set(copilot_tools.TOOL_REGISTRY.keys())

    monkeypatch.setattr(assistant_service, "has_aws_credentials", lambda: False)
    weather_service._LAST_NETWORK_FAILURE_TS = 0.0
    with patch("services.weather_service._fetch_open_meteo", side_effect=RuntimeError("offline")):
        r_fc = assistant_service.generate_assistant_reply("Will Delhi experience fog in the next 6 hours?", city="Delhi")
        assert "get_hourly_forecast" in r_fc["tools_used"]

        r_cmp = assistant_service.generate_assistant_reply("Compare Delhi and Chandigarh", city="Delhi")
        assert "compare_city_risks" in r_cmp["tools_used"]

        r_mp = assistant_service.generate_assistant_reply("Show ML model performance and XGBoost benchmark", city="Delhi")
        assert "get_model_performance" in r_mp["tools_used"]
        assert "synthetic" in r_mp["reply"].lower()

        r_hi = assistant_service.generate_assistant_reply("दिल्ली से आगरा मार्ग कैसा है?", city="Delhi", destination="Agra", language="Hindi")
        assert r_hi["language"] == "Hindi"
        assert "IMD" in r_hi["reply"]
    weather_service._LAST_NETWORK_FAILURE_TS = 0.0


def test_sentinel_scan_and_lambda_handler(tmp_path, monkeypatch):
    monkeypatch.setattr(history_service, "LOCAL_HISTORY_PATH", tmp_path / "hist.json")
    monkeypatch.setattr(alert_service, "LOCAL_ALERTS_PATH", tmp_path / "alerts.json")
    monkeypatch.setattr(history_service, "has_aws_credentials", lambda: False)
    monkeypatch.setattr(alert_service, "has_aws_credentials", lambda: False)

    weather_service._LAST_NETWORK_FAILURE_TS = 0.0
    with patch("services.weather_service._fetch_open_meteo", side_effect=RuntimeError("offline")):
        resp1 = sentinel_lambda.lambda_handler({"cities": ["Agra", "Jaipur"], "cooldown_minutes": 60})
        resp2 = sentinel_lambda.lambda_handler({"cities": ["Agra", "Jaipur"], "cooldown_minutes": 60})
    weather_service._LAST_NETWORK_FAILURE_TS = 0.0

    assert resp1["statusCode"] == 200
    body1 = json.loads(resp1["body"])
    body2 = json.loads(resp2["body"])
    assert body1["cities_scanned"] == 2
    assert body1["sns_confirmed_sent"] == 0  # never claims SNS sent in demo mode
    assert body2["alerts_deduplicated"] >= 1 or body1["alerts_triggered"] == 0


def test_route_alternatives_and_monitoring_report(tmp_path, monkeypatch):
    monkeypatch.setattr(history_service, "LOCAL_HISTORY_PATH", tmp_path / "hist.json")
    monkeypatch.setattr(history_service, "has_aws_credentials", lambda: False)

    weather_service._LAST_NETWORK_FAILURE_TS = 0.0
    with patch("services.weather_service._fetch_open_meteo", side_effect=RuntimeError("offline")):
        plan = route_service.plan_corridor_trip("Delhi", "Agra")
    weather_service._LAST_NETWORK_FAILURE_TS = 0.0

    assert len(plan["alternative_windows"]) >= 3
    assert 0 <= plan["journey_exposure_index"] <= 100
    assert "city-level" in plan["spatial_caveat"].lower()

    mon = monitoring_service.compute_monitoring_report()
    assert "model_version" in mon
    assert "ground-truth" in mon["honest_caveat"].lower()
