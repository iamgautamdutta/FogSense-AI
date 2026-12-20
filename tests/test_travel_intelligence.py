"""Phase 4 tests: corridor road-segment risk estimation & experimental Q-Learning RL optimizer."""

from __future__ import annotations

from ml.rl_departure import (
    ACTION_LABELS,
    recommend_departure_action,
    train_and_evaluate_rl_departure,
)
from services.route_service import assess_route_segments


def _mock_city_weather(city: str, temp: float, rh: float, wind: float, vis: float | None) -> dict:
    return {
        "city": city,
        "is_live": True,
        "observed_at": "2026-12-20T06:00:00+05:30",
        "temperature_c": temp,
        "dew_point_c": temp - 0.6 if rh > 90 else temp - 6.0,
        "humidity_pct": rh,
        "wind_speed_kmh": wind,
        "pressure_hpa": 1018.0,
        "visibility_m": vis,
        "hour_of_day": 6,
        "month": 12,
        "hourly": [
            {
                "time": f"2026-12-20T{6 + i:02d}:00:00",
                "temperature_c": temp + i * 0.5,
                "humidity_pct": max(45.0, rh - i * 3.0),
                "wind_speed_kmh": wind + i * 0.5,
                "pressure_hpa": 1018.0,
                "visibility_m": vis,
            }
            for i in range(6)
        ],
    }


def test_assess_route_segments_distinguishes_endpoints_from_interpolated():
    ow = _mock_city_weather("Delhi", 8.0, 96.0, 2.0, 180.0)
    dw = _mock_city_weather("Agra", 12.0, 74.0, 7.0, 1200.0)
    res = assess_route_segments("Delhi", "Agra", origin_weather_override=ow, dest_weather_override=dw)
    segs = res["segments"]
    assert len(segs) == 5
    assert segs[0]["data_basis"] == "endpoint_weather"
    assert segs[0]["measured_visibility_m"] == 180.0
    assert segs[-1]["data_basis"] == "endpoint_weather"
    assert segs[-1]["measured_visibility_m"] == 1200.0
    # Critical integrity check: intermediate segments must NEVER fabricate measured visibility!
    for mid in segs[1:-1]:
        assert mid["data_basis"] == "interpolated_regional_estimate"
        assert mid["measured_visibility_m"] is None
    assert 0 <= res["overall_route_risk_score"] <= 100
    assert "NOT road-sensor" in res["disclaimer"]


def test_rl_departure_training_and_baseline_comparison():
    report = train_and_evaluate_rl_departure(n_train_episodes=1500, n_eval_episodes=300, save_artifacts=True)
    assert report["ok"] is True
    assert report["experimental"] is True
    assert report["data_origin"] == "simulated_historical_weather"
    names = [r["strategy"] for r in report["comparison"]]
    assert "Immediate Departure" in names
    assert "Lowest Risk (No Wait Limit, <=6h)" in names
    assert "Lowest Risk (Wait Cap <=3h)" in names
    assert "FogSense RL (Q-Learning, Experimental)" in names
    rl_row = report["comparison"][-1]
    imm_row = report["comparison"][0]
    # RL should outperform blind immediate departure on average reward / fog exposure
    assert rl_row["mean_reward"] >= imm_row["mean_reward"]


def test_rl_recommend_action_returns_valid_experimental_choice():
    rec = recommend_departure_action(hourly_ranks=[3, 3, 2, 0, 0], current_hour=5, waited_hours=0)
    assert rec["experimental"] is True
    assert rec["recommended_action"] in ACTION_LABELS.values()
    assert 0 <= rec["recommended_wait_hours"] <= 3
    assert "NOT guaranteed safe" in rec["disclaimer"]
