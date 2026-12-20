"""Fog severity inference service supporting Local Joblib and AWS SageMaker."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import pandas as pd

from config import DEFAULT_MODEL_PATH, METRICS_PATH, RISK_LEVELS, get_settings
from ml.explain import explain_with_shap
from ml.preprocessing import (
    assert_no_leakage,
    classify_visibility_band,
    compute_safe_speed_guideline,
    engineer_features,
    validate_weather_input,
)

logger = logging.getLogger(__name__)


@lru_cache(maxsize=2)
def load_model_bundle(model_path_str: str = str(DEFAULT_MODEL_PATH)) -> Dict[str, Any]:
    """Load and cache the trained Joblib model bundle."""
    path = Path(model_path_str)
    if not path.exists():
        # Attempt lazy download from S3 if configured
        settings = get_settings()
        if settings.s3_bucket and settings.mode != "demo":
            try:
                from aws.s3_service import S3Service

                s3 = S3Service(bucket=settings.s3_bucket, region=settings.aws_region)
                s3.download_file(settings.s3_model_key, path)
            except Exception as exc:
                logger.warning("Could not download model from S3: %s", exc)

    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {path}. Run `python -m ml.train_model` to train it."
        )

    bundle = joblib.load(path)
    assert_no_leakage(list(bundle.get("feature_columns", [])))
    return bundle


def load_saved_metrics() -> Optional[Dict[str, Any]]:
    """Return saved model evaluation metrics JSON if available."""
    if METRICS_PATH.exists():
        try:
            return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        except Exception:
            return None
    try:
        bundle = load_model_bundle()
        return bundle.get("metrics")
    except Exception:
        return None


def predict_fog_risk(
    weather_input: Dict[str, object],
    city: str = "Delhi",
    measured_visibility_m: Optional[float] = None,
    model_path: Optional[Path] = None,
    use_sagemaker_if_available: bool = True,
) -> Dict[str, Any]:
    """Predict fog severity risk from meteorological features (NO visibility leakage).

    Args:
        weather_input: Dict with temperature_c, humidity_pct, wind_speed_kmh,
            pressure_hpa, hour_of_day, optional dew_point_c and month.
        city: Location label for tracking and logging.
        measured_visibility_m: Optional OBSERVED visibility in meters. NEVER fed
            to the ML model; returned alongside as an independent observation.
        model_path: Override path to Joblib model bundle.
        use_sagemaker_if_available: Use AWS SageMaker endpoint when configured.
    """
    cleaned = validate_weather_input(weather_input)
    settings = get_settings()
    feature_df = engineer_features(pd.DataFrame([cleaned]))
    assert_no_leakage(list(feature_df.columns))

    bundle = load_model_bundle(str(model_path or DEFAULT_MODEL_PATH))
    model = bundle["model"]
    class_labels = bundle.get("class_labels", RISK_LEVELS)
    baseline_medians = bundle.get("baseline_medians", {})
    metadata = bundle.get("metadata", {})

    selected_name = metadata.get("model_name", metadata.get("model_type", "selected_model"))
    slug = str(selected_name).lower().replace(" ", "_").replace("(", "").replace(")", "")
    inference_backend = f"local_{slug}"
    probabilities_array = None

    if (
        use_sagemaker_if_available
        and settings.sagemaker_endpoint_name
        and settings.mode != "demo"
    ):
        try:
            from aws.sagemaker_service import SageMakerService

            sm = SageMakerService(
                endpoint_name=settings.sagemaker_endpoint_name,
                region=settings.aws_region,
            )
            sm_result = sm.predict(feature_df.iloc[0].to_dict())
            if sm_result and "probabilities" in sm_result:
                probabilities_array = [
                    float(sm_result["probabilities"].get(lbl, 0.0)) for lbl in class_labels
                ]
                inference_backend = f"aws_sagemaker:{settings.sagemaker_endpoint_name}"
        except Exception as exc:
            logger.warning("SageMaker inference failed; falling back to local model: %s", exc)

    if probabilities_array is None:
        raw_probs = model.predict_proba(feature_df)[0]
        probabilities_array = [float(p) for p in raw_probs]

    best_idx = int(max(range(len(probabilities_array)), key=lambda i: probabilities_array[i]))
    risk_level = class_labels[best_idx]
    confidence = float(probabilities_array[best_idx])

    probabilities = {
        label: round(float(prob), 4) for label, prob in zip(class_labels, probabilities_array)
    }

    # SHAP explanations (with graceful perturbation fallback for non-tree models)
    explanation_bundle = explain_with_shap(
        model=model,
        feature_row=feature_df,
        baseline_medians=baseline_medians,
        predicted_class_idx=best_idx,
        top_k=5,
    )
    explanations = explanation_bundle["factors"]

    measured_vis_band = None
    if measured_visibility_m is not None:
        measured_vis_band = classify_visibility_band(float(measured_visibility_m))

    # Effective safety advisory considers the worse of predicted risk & measured visibility
    effective_risk = risk_level
    if measured_vis_band is not None:
        if RISK_LEVELS.index(measured_vis_band) > RISK_LEVELS.index(risk_level):
            effective_risk = measured_vis_band

    guideline = compute_safe_speed_guideline(effective_risk, measured_visibility_m)

    return {
        "city": city,
        "risk_level": risk_level,
        "effective_safety_risk": effective_risk,
        "confidence": round(confidence, 4),
        "probabilities": probabilities,
        "inputs": cleaned,
        "engineered_features": {
            k: round(float(v), 4) for k, v in feature_df.iloc[0].to_dict().items()
        },
        "measured_visibility_m": (
            round(float(measured_visibility_m), 0) if measured_visibility_m is not None else None
        ),
        "measured_visibility_band": measured_vis_band,
        "visibility_used_in_model": False,
        "data_leakage_prevented": True,
        "factor_explanations": explanations,
        "explanation_method": explanation_bundle["method"],
        "explanation_narrative": explanation_bundle["narrative"],
        "explanation_narrative_hi": explanation_bundle.get("narrative_hi", ""),
        "explanation_disclaimer": explanation_bundle["disclaimer"],
        "explanation_disclaimer_hi": explanation_bundle.get("disclaimer_hi", ""),
        "shap_available": explanation_bundle["shap_available"],
        "safety_guideline": guideline,
        "inference_backend": inference_backend,
        "selected_model_name": metadata.get("model_name", metadata.get("model_type", "RandomForest")),
        "model_version": metadata.get("model_version", "rf-v1.0"),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
