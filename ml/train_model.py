"""Train and persist the FogSense AI Random Forest fog severity model.

Usage:
    python -m ml.train_model
    python -m ml.train_model --dataset data/sample_weather.csv --output models/fog_model.joblib
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import DEFAULT_MODEL_PATH, METRICS_PATH, SAMPLE_DATASET_PATH
from ml.dataset_builder import generate_synthetic_winter_dataset
from ml.evaluate import evaluate_classifier
from ml.preprocessing import (
    ENGINEERED_FEATURES,
    FEATURE_LABELS,
    RAW_MODEL_FEATURES,
    RISK_LABELS,
    assert_no_leakage,
    classify_visibility_band,
    engineer_features,
)

LABEL_TO_IDX = {label: idx for idx, label in enumerate(RISK_LABELS)}


def load_or_create_dataset(dataset_path: Path, n_samples: int = 6000) -> pd.DataFrame:
    """Load CSV dataset, generating physics-based sample data if missing."""
    if not dataset_path.exists():
        print(f"Dataset not found at {dataset_path}; generating synthetic winter dataset...")
        return generate_synthetic_winter_dataset(n_samples=n_samples, output_path=dataset_path)
    return pd.read_csv(dataset_path)


def train_pipeline(
    dataset_path: Path = SAMPLE_DATASET_PATH,
    model_output_path: Path = DEFAULT_MODEL_PATH,
    metrics_output_path: Path = METRICS_PATH,
    random_state: int = 42,
    test_size: float = 0.2,
    regenerate: bool = False,
) -> Dict[str, Any]:
    """Train Random Forest classifier with anti-leakage checks and full evaluation."""
    if regenerate or not dataset_path.exists():
        df = generate_synthetic_winter_dataset(n_samples=6000, seed=random_state, output_path=dataset_path)
    else:
        df = load_or_create_dataset(dataset_path)

    # Derive target labels from visibility only if risk_level is missing
    if "risk_level" not in df.columns:
        if "visibility_m" not in df.columns:
            raise ValueError("Dataset must contain either 'risk_level' or 'visibility_m' for labeling.")
        df["risk_level"] = df["visibility_m"].apply(classify_visibility_band)

    df = df.dropna(subset=["temperature_c", "dew_point_c", "humidity_pct", "wind_speed_kmh", "pressure_hpa", "hour_of_day", "risk_level"]).copy()

    # Build strictly non-visibility engineered features
    X = engineer_features(df)
    assert_no_leakage(list(X.columns))
    y = df["risk_level"].map(LABEL_TO_IDX)
    if y.isna().any():
        unknown = df.loc[y.isna(), "risk_level"].unique().tolist()
        raise ValueError(f"Unknown risk_level values in dataset: {unknown}")
    y = y.astype(int).to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Train primary Random Forest Classifier
    rf = RandomForestClassifier(
        n_estimators=260,
        max_depth=16,
        min_samples_split=6,
        min_samples_leaf=3,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=random_state,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)

    # Stratified 5-fold cross-validation on training split
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    cv_macro_f1 = cross_val_score(rf, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1)
    cv_accuracy = cross_val_score(rf, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)

    # Baseline comparison: Logistic Regression (linear baseline)
    baseline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state)),
        ]
    )
    baseline.fit(X_train, y_train)
    baseline_metrics = evaluate_classifier(baseline, X_test, y_test, RISK_LABELS)

    # Full held-out evaluation for Random Forest
    eval_metrics = evaluate_classifier(rf, X_test, y_test, RISK_LABELS)

    # Feature importances (Gini importance)
    importances = sorted(
        [
            {
                "feature": col,
                "label": FEATURE_LABELS.get(col, col),
                "importance": round(float(imp), 4),
            }
            for col, imp in zip(ENGINEERED_FEATURES, rf.feature_importances_)
        ],
        key=lambda x: x["importance"],
        reverse=True,
    )

    # Store training medians for local perturbation-based explanations
    baseline_medians = {col: float(np.median(X_train[col])) for col in ENGINEERED_FEATURES}

    data_sources = (
        sorted(df["data_source"].dropna().unique().tolist())
        if "data_source" in df.columns
        else ["unspecified"]
    )
    class_distribution = {
        label: int((df["risk_level"] == label).sum()) for label in RISK_LABELS
    }

    trained_at = datetime.now(timezone.utc).isoformat()
    model_version = f"rf-v1.0-{datetime.now(timezone.utc).strftime('%Y%m%d')}"

    metadata = {
        "model_type": "RandomForestClassifier",
        "model_version": model_version,
        "trained_at_utc": trained_at,
        "dataset_path": str(dataset_path.name),
        "data_sources": data_sources,
        "total_samples": int(len(df)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "class_distribution": class_distribution,
        "raw_features": RAW_MODEL_FEATURES,
        "engineered_features": ENGINEERED_FEATURES,
        "leakage_audit_passed": True,
        "visibility_excluded_from_features": True,
        "notes": (
            "Measured visibility is strictly excluded from model features to prevent target leakage. "
            "Metrics reflect performance on the documented dataset split above and are NOT claims of "
            "field-validated meteorological forecasting accuracy."
        ),
    }

    full_metrics = {
        **eval_metrics,
        "cv_5fold_accuracy_mean": round(float(cv_accuracy.mean()), 4),
        "cv_5fold_accuracy_std": round(float(cv_accuracy.std()), 4),
        "cv_5fold_macro_f1_mean": round(float(cv_macro_f1.mean()), 4),
        "cv_5fold_macro_f1_std": round(float(cv_macro_f1.std()), 4),
        "baseline_logistic_regression": {
            "accuracy": baseline_metrics["accuracy"],
            "macro_f1": baseline_metrics["macro_f1"],
            "balanced_accuracy": baseline_metrics["balanced_accuracy"],
        },
        "feature_importances": importances,
        "metadata": metadata,
    }

    bundle = {
        "model": rf,
        "class_labels": RISK_LABELS,
        "raw_features": RAW_MODEL_FEATURES,
        "feature_columns": ENGINEERED_FEATURES,
        "baseline_medians": baseline_medians,
        "metadata": metadata,
        "metrics": full_metrics,
    }

    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_output_path, compress=3)

    metrics_output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_output_path.write_text(json.dumps(full_metrics, indent=2), encoding="utf-8")

    return full_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FogSense AI Random Forest model.")
    parser.add_argument("--dataset", type=Path, default=SAMPLE_DATASET_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--metrics", type=Path, default=METRICS_PATH)
    parser.add_argument("--regenerate", action="store_true")
    args = parser.parse_args()

    metrics = train_pipeline(
        dataset_path=args.dataset,
        model_output_path=args.output,
        metrics_output_path=args.metrics,
        regenerate=args.regenerate,
    )
    print("=== FogSense AI Model Training Complete ===")
    print(f"Model saved to: {args.output}")
    print(f"Data sources:   {metrics['metadata']['data_sources']}")
    print(f"Samples:        train={metrics['metadata']['train_samples']}, test={metrics['metadata']['test_samples']}")
    print(f"Test Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Macro F1:       {metrics['macro_f1']:.4f}")
    print(f"Within-1-Tier:  {metrics['within_one_tier_accuracy']:.4f}")
    print(f"CV-5 Macro F1:  {metrics['cv_5fold_macro_f1_mean']:.4f} +/- {metrics['cv_5fold_macro_f1_std']:.4f}")
    print(f"Baseline LR F1: {metrics['baseline_logistic_regression']['macro_f1']:.4f}")
    print(f"Leakage Check:  PASSED (visibility excluded from features)")


if __name__ == "__main__":
    main()
