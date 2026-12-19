"""Automated tests for weather, alert deduplication, history, and assistant services."""

from __future__ import annotations

from unittest.mock import patch

from services import alert_service, assistant_service, history_service, weather_service


def test_weather_demo_fallback_is_explicitly_labeled():
    weather_service._LAST_NETWORK_FAILURE_TS = 0.0
    with patch("services.weather_service._fetch_open_meteo", side_effect=RuntimeError("offline")):
        res = weather_service.get_city_weather("Delhi", allow_demo_fallback=True)
    weather_service._LAST_NETWORK_FAILURE_TS = 0.0
    assert res["is_live"] is False
    assert res["source"] == "demo_sample"
    assert "DEMO MODE" in res["source_label"]
    assert res["temperature_c"] is not None
    assert len(res["hourly"]) == 24


def test_alert_deduplication_suppresses_repeat_event(tmp_path, monkeypatch):
    alerts_file = tmp_path / "alerts.json"
    monkeypatch.setattr(alert_service, "LOCAL_ALERTS_PATH", alerts_file)
    monkeypatch.setattr(alert_service, "has_aws_credentials", lambda: False)

    pred = {
        "city": "Agra",
        "risk_level": "SEVERE RISK",
        "confidence": 0.89,
        "measured_visibility_m": 150.0,
        "safety_guideline": "Delay non-essential travel.",
    }

    first = alert_service.evaluate_and_dispatch_alert(pred, visibility_threshold_m=500, cooldown_minutes=60)
    assert first["triggered"] is True
    assert first["deduplicated"] is False

    second = alert_service.evaluate_and_dispatch_alert(pred, visibility_threshold_m=500, cooldown_minutes=60)
    assert second["triggered"] is True
    assert second["deduplicated"] is True

    # Low risk with good visibility does not trigger
    low_pred = {"city": "Jaipur", "risk_level": "LOW RISK", "confidence": 0.92, "measured_visibility_m": 4000.0}
    third = alert_service.evaluate_and_dispatch_alert(low_pred, visibility_threshold_m=500, cooldown_minutes=60)
    assert third["triggered"] is False


def test_history_local_store_roundtrip(tmp_path, monkeypatch):
    hist_file = tmp_path / "history.json"
    monkeypatch.setattr(history_service, "LOCAL_HISTORY_PATH", hist_file)
    monkeypatch.setattr(history_service, "has_aws_credentials", lambda: False)

    saved = history_service.save_prediction(
        {
            "city": "Chandigarh",
            "risk_level": "MODERATE RISK",
            "confidence": 0.72,
            "inputs": {"temperature_c": 10.0},
        }
    )
    assert saved["storage_backend"] == "local_demo_json"

    items = history_service.list_predictions(city="Chandigarh", seed_if_empty=False)
    assert len(items) == 1
    assert items[0]["city"] == "Chandigarh"


def test_assistant_demo_reply_safety_caveat_and_route(monkeypatch):
    monkeypatch.setattr(assistant_service, "has_aws_credentials", lambda: False)
    with patch("services.weather_service._fetch_open_meteo", side_effect=RuntimeError("offline")):
        res = assistant_service.generate_assistant_reply(
            question="Is it safe to travel from Delhi to Agra right now?",
            city="Delhi",
            destination="Agra",
        )
    assert res["is_bedrock"] is False
    assert "Delhi" in res["reply"]
    assert "Agra" in res["reply"]
    assert "official" in res["reply"].lower()
    assert "cannot confirm that any road is safe" in res["reply"].lower()


def test_assistant_hindi_mode(monkeypatch):
    monkeypatch.setattr(assistant_service, "has_aws_credentials", lambda: False)
    with patch("services.weather_service._fetch_open_meteo", side_effect=RuntimeError("offline")):
        res = assistant_service.generate_assistant_reply(
            question="दिल्ली से आगरा यात्रा कैसी है?",
            city="Delhi",
            destination="Agra",
            language="Hindi",
        )
    assert res["language"] == "Hindi"
    assert "कोहरा" in res["reply"]
    assert "IMD" in res["reply"]


def test_route_planner_returns_best_window():
    from services import route_service, weather_service
    from ui.charts import make_corridor_timeline_heatmap, make_sensitivity_curve_chart
    import pandas as pd

    weather_service._LAST_NETWORK_FAILURE_TS = 0.0
    with patch("services.weather_service._fetch_open_meteo", side_effect=RuntimeError("offline")):
        plan = route_service.plan_corridor_trip("Delhi", "Agra")
    weather_service._LAST_NETWORK_FAILURE_TS = 0.0

    assert "error" not in plan
    assert plan["origin"] == "Delhi"
    assert plan["destination"] == "Agra"
    assert len(plan["timeline_df"]) == 24
    assert plan["best_window"]
    assert "Trip Safety Brief" in route_service.format_trip_brief_markdown(plan)
    assert make_corridor_timeline_heatmap(plan["timeline_df"], "Delhi", "Agra")
    sweep = pd.DataFrame([{"val": 50.0, "elevated_prob_pct": 10.0, "low_prob_pct": 80.0}])
    assert make_sensitivity_curve_chart(sweep, "val", "Relative Humidity (%)")
