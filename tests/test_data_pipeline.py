"""Phase 2 tests: dataset engineering, separate pipelines, visibility regression & training-only SMOTE."""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import SAMPLE_DATASET_PATH
from ml.benchmark import apply_training_smote
from ml.data_pipeline import (
    CANONICAL_SCHEMA,
    clean_and_validate_dataset,
    compute_dataset_version,
    extract_verified_visibility_observations,
    ingest_current_observation,
    ingest_hourly_forecast,
    load_historical_observations,
)
from ml.visibility_regression import train_visibility_regressor


def test_clean_and_validate_handles_dups_outliers_geo_and_tz():
    raw = pd.DataFrame(
        [
            {
                "timestamp": "2024-01-10T05:00:00",
                "city": "Delhi",
                "latitude": 28.6139,
                "longitude": 77.2090,
                "month": 1,
                "hour_of_day": 5,
                "temperature_c": 8.0,
                "dew_point_c": 11.0,  # physically > temp; must clamp <= temp
                "humidity_pct": 95.0,
                "wind_speed_kmh": 2.0,
                "pressure_hpa": 1018.0,
                "visibility_m": 150.0,
                "data_source": "open_meteo_observed",
            },
            # Duplicate of row 1
            {
                "timestamp": "2024-01-10T05:00:00",
                "city": "Delhi",
                "latitude": 28.6139,
                "longitude": 77.2090,
                "month": 1,
                "hour_of_day": 5,
                "temperature_c": 8.0,
                "dew_point_c": 7.2,
                "humidity_pct": 95.0,
                "wind_speed_kmh": 2.0,
                "pressure_hpa": 1018.0,
                "visibility_m": 150.0,
                "data_source": "open_meteo_observed",
            },
            # Geo mismatch + outlier wind speed + synthetic source
            {
                "timestamp": "2024-01-11T06:00:00",
                "city": "Agra",
                "latitude": 12.0,  # wrong latitude for Agra
                "longitude": 78.0,
                "month": 1,
                "hour_of_day": 6,
                "temperature_c": 10.0,
                "dew_point_c": None,
                "humidity_pct": 85.0,
                "wind_speed_kmh": 180.0,  # outlier > 120 km/h
                "pressure_hpa": 1016.0,
                "visibility_m": 400.0,
                "data_source": "synthetic_physics_based",
            },
        ]
    )
    cleaned, report = clean_and_validate_dataset(raw)
    assert report["duplicates_removed"] == 1
    assert report["clean_rows"] == 2
    assert report["geo_mismatches"] == 1
    assert report["outliers_flagged"].get("wind_speed_kmh") == 1
    assert "+05:30" in str(cleaned["timestamp"].iloc[0])
    assert cleaned.loc[cleaned["city"] == "Delhi", "dew_point_c"].iloc[0] <= 8.0
    assert pd.notna(cleaned.loc[cleaned["city"] == "Agra", "dew_point_c"].iloc[0])
    for col in CANONICAL_SCHEMA:
        assert col in cleaned.columns
    # Unmeasured columns must stay NaN (never fabricated!)
    assert cleaned["precipitation_mm"].isna().all()
    assert compute_dataset_version(cleaned, prefix="winter") == report["dataset_version"]


def test_separate_streams_never_mix_forecast_or_synthetic_with_verified():
    snap = {
        "city": "Delhi",
        "is_live": True,
        "temperature_c": 11.0,
        "humidity_pct": 88.0,
        "wind_speed_kmh": 4.0,
        "pressure_hpa": 1017.0,
        "visibility_m": 320.0,
        "observed_at": "2026-12-20T06:00:00+05:30",
        "hourly": [
            {"time": "2026-12-20T07:00:00", "temperature_c": 11.5, "humidity_pct": 86.0, "wind_speed_kmh": 5.0, "pressure_hpa": 1017.2, "visibility_m": 400.0},
            {"time": "2026-12-20T08:00:00", "temperature_c": 13.0, "humidity_pct": 78.0, "wind_speed_kmh": 7.0, "pressure_hpa": 1016.8, "visibility_m": 900.0},
        ],
    }
    cur = ingest_current_observation(snap)
    fc_df = ingest_hourly_forecast(snap)
    assert cur["stream_type"] == "current_observation"
    assert cur["observation_quality"] == "observed_verified"
    assert (fc_df["observation_quality"] == "forecast_not_observed").all()
    assert fc_df["risk_level"].isna().all()

    mixed = pd.concat(
        [
            pd.DataFrame([{k: v for k, v in cur.items() if k != "stream_type"}]),
            fc_df,
            pd.DataFrame(
                [
                    {
                        **{k: v for k, v in cur.items() if k != "stream_type"},
                        "data_source": "synthetic_physics_based",
                        "observation_quality": "synthetic_reference",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    verified = extract_verified_visibility_observations(mixed)
    assert len(verified) == 1
    assert verified["data_source"].iloc[0] == "open_meteo_observed"


def test_load_historical_sample_dataset_quality_and_version():
    df, report = load_historical_observations(SAMPLE_DATASET_PATH)
    assert len(df) > 5000
    assert report["contains_synthetic_data"] is True
    assert report["verified_observed_rows"] == 0
    assert report["dataset_version"].startswith("winter-")


def test_apply_training_smote_balances_classes_without_nans():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(60, 4)), columns=["a", "b", "c", "d"])
    y = np.array([0] * 40 + [1] * 12 + [2] * 8)
    X_res, y_res = apply_training_smote(X, y, k_neighbors=3, random_state=42)
    _, counts = np.unique(y_res, return_counts=True)
    assert len(X_res) == 120
    assert list(counts) == [40, 40, 40]
    assert not X_res.isna().any().any()


def test_visibility_regression_experiment_tags_estimated_not_measured():
    report = train_visibility_regressor(SAMPLE_DATASET_PATH, save_artifacts=True)
    assert report["ok"] is True
    assert report["is_measured_visibility"] is False
    assert report["prediction_kind"] == "model_estimated_visibility_m"
    assert report["leakage_audit_passed"] is True
    assert report["real_world_verified_only"] is False
    assert report["metrics_random_split"]["mae_meters"] > 0
