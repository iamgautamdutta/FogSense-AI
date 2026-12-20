"""Phase 3 tests: +24h multi-horizon forecasting, error tracking & Hindi SHAP explanations."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

from ml.predict import predict_fog_risk
from services.forecast_service import (
    DEFAULT_HORIZONS,
    evaluate_forecast_errors,
    forecast_fog_horizons,
    record_forecast_snapshot,
)


def _make_25h_weather_override(city: str = "Delhi") -> dict:
    base = datetime(2026, 12, 20, 6, 0, 0)
    hourly = []
    for i in range(25):
        ts = base + timedelta(hours=i)
        # Morning fog easing in afternoon and returning overnight
        rh = 96.0 if (i <= 3 or i >= 20) else 62.0
        temp = 8.0 + (10.0 if 7 <= i <= 14 else 0.0)
        hourly.append(
            {
                "time": ts.isoformat(),
                "temperature_c": temp,
                "humidity_pct": rh,
                "wind_speed_kmh": 2.0 if rh > 90 else 11.0,
                "pressure_hpa": 1019.0 if rh > 90 else 1015.0,
                "visibility_m": 150.0 if rh > 90 else 4500.0,
            }
        )
    return {
        "city": city,
        "is_live": True,
        "source_label": "Open-Meteo Live",
        "observed_at": base.isoformat(),
        "fetched_at": base.isoformat() + "+05:30",
        "temperature_c": 8.0,
        "dew_point_c": 7.5,
        "humidity_pct": 96.0,
        "wind_speed_kmh": 2.0,
        "pressure_hpa": 1019.0,
        "visibility_m": 150.0,
        "hour_of_day": 6,
        "month": 12,
        "hourly": hourly,
    }


def test_default_horizons_include_24h_and_bilingual_narratives():
    assert 24 in DEFAULT_HORIZONS
    fc = forecast_fog_horizons("Delhi", weather_override=_make_25h_weather_override())
    horizons = [p["horizon_hours"] for p in fc["points"]]
    assert horizons == [0, 1, 3, 6, 12, 24]
    assert fc["points"][0]["is_forecast"] is False
    assert fc["points"][-1]["horizon_label"] == "+24h"
    assert fc["points"][-1]["is_forecast"] is True
    assert fc["points"][-1]["explanation_narrative"]
    # Pure Hindi Devanagari characters present
    assert any("\u0900" <= ch <= "\u097f" for ch in fc["points"][-1]["explanation_narrative_hi"])


def test_forecast_error_tracking_against_observed_visibility(tmp_path: Path):
    log_file = tmp_path / "forecast_log.json"
    fc = forecast_fog_horizons("Delhi", weather_override=_make_25h_weather_override())
    added = record_forecast_snapshot(fc, path=log_file)
    assert added == 5  # +1, +3, +6, +12, +24 (excludes current)

    # Match the +1h forecast against a real observed visibility of 120 m (SEVERE RISK)
    t_1h = fc["points"][1]["timestamp"]
    stats = evaluate_forecast_errors("Delhi", t_1h, observed_visibility_m=120.0, path=log_file)
    assert stats["matched_now"] == 1
    assert stats["total_evaluated"] == 1
    assert stats["exact_match_rate"] is not None
    assert stats["mean_tier_error"] is not None

    # Unmatched timestamp does not fabricate additional matches
    stats2 = evaluate_forecast_errors("Agra", t_1h, observed_visibility_m=800.0, path=log_file)
    assert stats2["matched_now"] == 0
    assert stats2["total_evaluated"] == 1


def test_predict_fog_risk_exposes_hindi_shap_explanations():
    pred = predict_fog_risk(
        {
            "temperature_c": 7.5,
            "humidity_pct": 95.0,
            "wind_speed_kmh": 1.8,
            "pressure_hpa": 1020.0,
            "hour_of_day": 5,
            "month": 1,
        },
        city="Delhi",
    )
    assert pred["explanation_narrative_hi"]
    assert any("\u0900" <= ch <= "\u097f" for ch in pred["explanation_narrative_hi"])
    assert pred["explanation_disclaimer_hi"]
    assert pred["factor_explanations"][0]["label_hi"]
    assert pred["factor_explanations"][0]["summary_hi"]
