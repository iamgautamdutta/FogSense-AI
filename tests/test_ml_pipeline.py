"""Automated tests for FogSense AI ML pipeline."""

from __future__ import annotations

import pandas as pd
import pytest

from config import DEFAULT_MODEL_PATH, RISK_LEVELS
from ml.predict import load_model_bundle, load_saved_metrics, predict_fog_risk
from ml.preprocessing import (
    ENGINEERED_FEATURES,
    assert_no_leakage,
    classify_visibility_band,
    compute_dew_point_c,
    engineer_features,
    validate_weather_input,
)


def test_visibility_bands_match_imd_wmo_reference():
    assert classify_visibility_band(80) == "SEVERE RISK"
    assert classify_visibility_band(199) == "SEVERE RISK"
    assert classify_visibility_band(200) == "HIGH RISK"
    assert classify_visibility_band(499) == "HIGH RISK"
    assert classify_visibility_band(500) == "MODERATE RISK"
    assert classify_visibility_band(999) == "MODERATE RISK"
    assert classify_visibility_band(1000) == "LOW RISK"
    assert classify_visibility_band(4500) == "LOW RISK"


def test_anti_leakage_assertion_catches_visibility():
    with pytest.raises(ValueError, match="Target leakage"):
        assert_no_leakage(["temperature_c", "visibility_m", "humidity_pct"])
    with pytest.raises(ValueError, match="Target leakage"):
        assert_no_leakage(["temperature_c", "fog_label"])


def test_dew_point_physical_bound():
    dp = compute_dew_point_c(10.0, 95.0)
    assert dp <= 10.0
    assert dp > 8.0
    # 100% humidity => dew point equals temperature
    assert abs(compute_dew_point_c(12.0, 100.0) - 12.0) < 0.05


def test_feature_engineering_excludes_visibility():
    df = pd.DataFrame(
        [
            {
                "temperature_c": 8.0,
                "dew_point_c": 7.4,
                "humidity_pct": 96.0,
                "wind_speed_kmh": 2.0,
                "pressure_hpa": 1019.0,
                "hour_of_day": 5,
                "month": 1,
                "visibility_m": 90,  # should NEVER appear in engineered features
            }
        ]
    )
    feats = engineer_features(df)
    assert list(feats.columns) == ENGINEERED_FEATURES
    assert "visibility_m" not in feats.columns
    assert feats["cooling_window"].iloc[0] == 1.0
    assert feats["winter_peak"].iloc[0] == 1.0


def test_validate_weather_input_clamps_dew_point():
    cleaned = validate_weather_input(
        {"temperature_c": 9.0, "dew_point_c": 15.0, "humidity_pct": 120.0, "wind_speed_kmh": -3.0}
    )
    assert cleaned["dew_point_c"] <= cleaned["temperature_c"]
    assert cleaned["humidity_pct"] == 100.0
    assert cleaned["wind_speed_kmh"] == 0.0


def test_trained_model_bundle_and_metrics_exist():
    assert DEFAULT_MODEL_PATH.exists()
    bundle = load_model_bundle()
    assert bundle["metadata"]["leakage_audit_passed"] is True
    assert bundle["metadata"]["visibility_excluded_from_features"] is True
    assert_no_leakage(bundle["feature_columns"])

    metrics = load_saved_metrics()
    assert metrics is not None
    assert 0.5 < metrics["accuracy"] <= 1.0
    assert 0.4 < metrics["macro_f1"] <= 1.0
    assert len(metrics["confusion_matrix"]) == 4


def test_predict_fog_risk_monotonic_behavior_and_no_leakage():
    dense_inputs = {
        "temperature_c": 7.0,
        "humidity_pct": 97.0,
        "wind_speed_kmh": 1.2,
        "pressure_hpa": 1021.0,
        "hour_of_day": 5,
        "month": 1,
    }
    clear_inputs = {
        "temperature_c": 22.0,
        "humidity_pct": 38.0,
        "wind_speed_kmh": 16.0,
        "pressure_hpa": 1012.0,
        "hour_of_day": 14,
        "month": 11,
    }

    pred_dense_no_vis = predict_fog_risk(dense_inputs, city="Agra", measured_visibility_m=None)
    pred_dense_high_vis = predict_fog_risk(dense_inputs, city="Agra", measured_visibility_m=8000.0)
    pred_clear = predict_fog_risk(clear_inputs, city="Jaipur", measured_visibility_m=None)

    # Critical proof: changing measured_visibility_m must NOT alter ML model probabilities!
    assert pred_dense_no_vis["probabilities"] == pred_dense_high_vis["probabilities"]
    assert pred_dense_no_vis["risk_level"] == pred_dense_high_vis["risk_level"]
    assert pred_dense_no_vis["visibility_used_in_model"] is False
    assert pred_dense_no_vis["risk_level"] in {"HIGH RISK", "SEVERE RISK"}
    assert pred_clear["risk_level"] == "LOW RISK"

    # Probabilities sum to ~1
    assert abs(sum(pred_dense_no_vis["probabilities"].values()) - 1.0) < 0.01
    assert set(pred_dense_no_vis["probabilities"].keys()) == set(RISK_LEVELS)
    assert len(pred_dense_no_vis["factor_explanations"]) > 0
