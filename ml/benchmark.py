"""Fair 6-model ML benchmarking and intelligent model selection for FogSense AI.

Compares:
  1. Logistic Regression (scaled pipeline)
  2. Random Forest Classifier
  3. XGBoost Classifier (when installed)
  4. Gradient Boosting Classifier
  5. Decision Tree Classifier
  6. Support Vector Machine (RBF, scaled pipeline with probability calibration)

Selection prioritizes safety-critical metrics rather than raw accuracy alone:
  - HIGH and SEVERE fog recall
  - Macro F1-score
  - False-negative rate on dangerous fog (HIGH/SEVERE misclassified as LOW/MODERATE)
  - 5-fold stratified CV Macro F1 (generalization)
  - Probability calibration (multiclass log loss)

Usage:
    python -m ml.benchmark
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import DEFAULT_MODEL_PATH, METRICS_PATH, MODELS_DIR, SAMPLE_DATASET_PATH
from ml.data_pipeline import clean_and_validate_dataset, save_dataset_quality_report
from ml.dataset_builder import generate_synthetic_winter_dataset
from ml.preprocessing import (
    ENGINEERED_FEATURES,
    FEATURE_LABELS,
    RAW_MODEL_FEATURES,
    RISK_LABELS,
    assert_no_leakage,
    classify_visibility_band,
    engineer_features,
)

BENCHMARK_OUTPUT_PATH = MODELS_DIR / "model_benchmark.json"
LABEL_TO_IDX = {lbl: idx for idx, lbl in enumerate(RISK_LABELS)}

# Documented weights for safety-first model selection (sum = 1.0)
SELECTION_WEIGHTS = {
    "high_severe_recall_avg": 0.30,
    "macro_f1": 0.25,
    "dangerous_specificity": 0.20,  # 1 - false_negative_rate on dangerous fog (HIGH/SEVERE -> LOW/MOD)
    "cv_5fold_macro_f1_mean": 0.15,
    "calibration_score": 0.10,      # max(0, 1 - log_loss)
}


def build_candidate_models(random_state: int = 42) -> Dict[str, Any]:
    """Build candidate ML models with fair class-imbalance handling and pipelines."""
    candidates: Dict[str, Any] = {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1200,
                        C=1.5,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=260,
            max_depth=16,
            min_samples_split=6,
            min_samples_leaf=3,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=180,
            learning_rate=0.07,
            max_depth=4,
            subsample=0.85,
            random_state=random_state,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=10,
            min_samples_split=10,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=random_state,
        ),
        "SVM (RBF)": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    SVC(
                        C=2.0,
                        kernel="rbf",
                        gamma="scale",
                        class_weight="balanced",
                        probability=True,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }

    try:
        from xgboost import XGBClassifier

        candidates["XGBoost"] = XGBClassifier(
            n_estimators=220,
            max_depth=5,
            learning_rate=0.07,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="multi:softprob",
            num_class=len(RISK_LABELS),
            eval_metric="mlogloss",
            random_state=random_state,
            n_jobs=-1,
            verbosity=0,
        )
    except ImportError:
        pass

    return candidates


def _compute_safety_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute HIGH/SEVERE recall and dangerous fog false-negative rate."""
    # Indices: 0=LOW, 1=MODERATE, 2=HIGH, 3=SEVERE
    high_mask = y_true == 2
    severe_mask = y_true == 3
    danger_mask = y_true >= 2

    high_recall = float((y_pred[high_mask] == 2).mean()) if high_mask.any() else 0.0
    severe_recall = float((y_pred[severe_mask] == 3).mean()) if severe_mask.any() else 0.0
    # Dangerous fog misclassified as LOW or MODERATE (under-warning!)
    dangerous_missed = int((y_pred[danger_mask] <= 1).sum())
    dangerous_total = int(danger_mask.sum())
    dangerous_fnr = float(dangerous_missed / dangerous_total) if dangerous_total > 0 else 0.0

    return {
        "high_recall": round(high_recall, 4),
        "severe_recall": round(severe_recall, 4),
        "high_severe_recall_avg": round((high_recall + severe_recall) / 2.0, 4),
        "dangerous_missed_count": dangerous_missed,
        "dangerous_total_count": dangerous_total,
        "dangerous_fnr": round(dangerous_fnr, 4),
    }


def apply_training_smote(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    k_neighbors: int = 5,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Pure-NumPy SMOTE-style minority interpolation applied ONLY to training data.

    Brings minority classes up to the median-to-max gap (capped at majority count)
    without adding external dependencies or touching validation/test splits.
    """
    rng = np.random.default_rng(random_state)
    X_arr = X_train.to_numpy(dtype=float)
    y_arr = np.asarray(y_train, dtype=int)
    classes, counts = np.unique(y_arr, return_counts=True)
    if len(classes) <= 1:
        return X_train, y_train
    target_count = int(counts.max())
    synthetic_X: List[np.ndarray] = [X_arr]
    synthetic_y: List[np.ndarray] = [y_arr]

    from sklearn.neighbors import NearestNeighbors

    for cls, cnt in zip(classes, counts):
        need = target_count - int(cnt)
        if need <= 0 or cnt < 2:
            continue
        cls_pts = X_arr[y_arr == cls]
        n_nbrs = min(k_neighbors + 1, len(cls_pts))
        nn = NearestNeighbors(n_neighbors=n_nbrs).fit(cls_pts)
        indices = nn.kneighbors(cls_pts, return_distance=False)
        gen = np.empty((need, X_arr.shape[1]), dtype=float)
        for i in range(need):
            src_i = int(rng.integers(0, len(cls_pts)))
            nbr_choices = indices[src_i][1:] if n_nbrs > 1 else [src_i]
            nbr_i = int(nbr_choices[int(rng.integers(0, len(nbr_choices)))])
            alpha = float(rng.random())
            gen[i] = cls_pts[src_i] + alpha * (cls_pts[nbr_i] - cls_pts[src_i])
        synthetic_X.append(gen)
        synthetic_y.append(np.full(need, cls, dtype=int))

    X_res = pd.DataFrame(np.vstack(synthetic_X), columns=X_train.columns)
    y_res = np.concatenate(synthetic_y)
    return X_res, y_res


def _evaluate_single_model(
    name: str,
    model: Any,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    X_temp_train: pd.DataFrame | None,
    y_temp_train: np.ndarray | None,
    X_temp_test: pd.DataFrame | None,
    y_temp_test: np.ndarray | None,
    random_state: int = 42,
    use_smote: bool = False,
) -> Tuple[Dict[str, Any], Any]:
    """Train, cross-validate, time, and evaluate one candidate model."""
    from sklearn.base import clone

    label_indices = list(range(len(RISK_LABELS)))

    # 1. Optional training-only SMOTE (NEVER touches test or CV val folds!)
    fit_X, fit_y = (
        apply_training_smote(X_train, y_train, random_state=random_state)
        if use_smote
        else (X_train, y_train)
    )

    # Fit & time training
    t0 = time.perf_counter()
    model.fit(fit_X, fit_y)
    train_time_ms = (time.perf_counter() - t0) * 1000.0

    # 2. Time inference on held-out test set
    t1 = time.perf_counter()
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    infer_total_ms = (time.perf_counter() - t1) * 1000.0
    infer_per_sample_ms = infer_total_ms / max(len(X_test), 1)

    # 3. Core metrics
    acc = float(accuracy_score(y_test, y_pred))
    bal_acc = float(balanced_accuracy_score(y_test, y_pred))
    macro_prec = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
    m_logloss = float(log_loss(y_test, y_proba, labels=label_indices))
    cm = confusion_matrix(y_test, y_pred, labels=label_indices)
    within_one = float((np.abs(np.asarray(y_pred) - np.asarray(y_test)) <= 1).mean())

    report = classification_report(
        y_test,
        y_pred,
        labels=label_indices,
        target_names=RISK_LABELS,
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        lbl: {
            "precision": round(float(report[lbl]["precision"]), 4),
            "recall": round(float(report[lbl]["recall"]), 4),
            "f1_score": round(float(report[lbl]["f1-score"]), 4),
            "support": int(report[lbl]["support"]),
        }
        for lbl in RISK_LABELS
    }

    safety = _compute_safety_metrics(np.asarray(y_test), np.asarray(y_pred))

    # 4. Confidence calibration summary
    max_probs = np.max(y_proba, axis=1)
    correct_mask = np.asarray(y_pred) == np.asarray(y_test)
    mean_conf_ok = float(max_probs[correct_mask].mean()) if correct_mask.any() else 0.0
    mean_conf_err = float(max_probs[~correct_mask].mean()) if (~correct_mask).any() else 0.0

    # 5. Stratified 5-fold CV Macro F1 on training split only (test untouched!)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    if use_smote:
        # Strict per-fold SMOTE inside CV so validation folds stay completely untouched
        cv_f1_list: List[float] = []
        cv_acc_list: List[float] = []
        for tr_i, va_i in cv.split(X_train, y_train):
            fx, fy = apply_training_smote(X_train.iloc[tr_i], y_train[tr_i], random_state=random_state)
            fold_model = clone(model)
            fold_model.fit(fx, fy)
            f_pred = fold_model.predict(X_train.iloc[va_i])
            cv_f1_list.append(float(f1_score(y_train[va_i], f_pred, average="macro", zero_division=0)))
            cv_acc_list.append(float(accuracy_score(y_train[va_i], f_pred)))
        cv_f1 = np.asarray(cv_f1_list)
        cv_acc = np.asarray(cv_acc_list)
    else:
        cv_f1 = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1)
        cv_acc = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)

    # 6. Chronological temporal validation (when timestamps exist)
    temporal_macro_f1 = None
    temporal_acc = None
    if X_temp_train is not None and X_temp_test is not None and len(X_temp_test) > 20:
        temp_model = clone(model)
        tx, ty = (
            apply_training_smote(X_temp_train, y_temp_train, random_state=random_state)
            if use_smote and y_temp_train is not None
            else (X_temp_train, y_temp_train)
        )
        temp_model.fit(tx, ty)
        ty_pred = temp_model.predict(X_temp_test)
        temporal_macro_f1 = round(float(f1_score(y_temp_test, ty_pred, average="macro", zero_division=0)), 4)
        temporal_acc = round(float(accuracy_score(y_temp_test, ty_pred)), 4)

    # 7. Composite safety-first selection score
    cal_score = max(0.0, 1.0 - m_logloss)
    selection_score = (
        SELECTION_WEIGHTS["high_severe_recall_avg"] * safety["high_severe_recall_avg"]
        + SELECTION_WEIGHTS["macro_f1"] * macro_f1
        + SELECTION_WEIGHTS["dangerous_specificity"] * (1.0 - safety["dangerous_fnr"])
        + SELECTION_WEIGHTS["cv_5fold_macro_f1_mean"] * float(cv_f1.mean())
        + SELECTION_WEIGHTS["calibration_score"] * cal_score
    )

    result = {
        "model_name": name,
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_precision": round(macro_prec, 4),
        "macro_recall": round(macro_rec, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "within_one_tier_accuracy": round(within_one, 4),
        "log_loss": round(m_logloss, 4),
        "mean_confidence_correct": round(mean_conf_ok, 4),
        "mean_confidence_incorrect": round(mean_conf_err, 4),
        "cv_5fold_accuracy_mean": round(float(cv_acc.mean()), 4),
        "cv_5fold_accuracy_std": round(float(cv_acc.std()), 4),
        "cv_5fold_macro_f1_mean": round(float(cv_f1.mean()), 4),
        "cv_5fold_macro_f1_std": round(float(cv_f1.std()), 4),
        "temporal_accuracy": temporal_acc,
        "temporal_macro_f1": temporal_macro_f1,
        "train_time_ms": round(train_time_ms, 1),
        "inference_total_ms": round(infer_total_ms, 2),
        "inference_per_sample_ms": round(infer_per_sample_ms, 4),
        "selection_score": round(float(selection_score), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "class_labels": RISK_LABELS,
        "test_samples": int(len(y_test)),
        "hyperparameters": {
            k: (str(v) if not isinstance(v, (int, float, bool, type(None))) else v)
            for k, v in model.get_params().items()
            if not k.startswith("clf__") or k in {"clf__C", "clf__kernel", "clf__max_iter", "clf__class_weight"}
        },
        **safety,
    }
    return result, model


def _extract_feature_importances(model: Any) -> List[Dict[str, object]]:
    """Extract normalized global feature importances from tree or linear models."""
    est = model.named_steps["clf"] if isinstance(model, Pipeline) else model
    raw_imp = None
    if hasattr(est, "feature_importances_"):
        raw_imp = np.asarray(est.feature_importances_, dtype=float)
    elif hasattr(est, "coef_"):
        raw_imp = np.mean(np.abs(np.asarray(est.coef_, dtype=float)), axis=0)

    if raw_imp is None or len(raw_imp) != len(ENGINEERED_FEATURES):
        return []
    total = float(raw_imp.sum()) or 1.0
    norm = raw_imp / total
    return sorted(
        [
            {
                "feature": col,
                "label": FEATURE_LABELS.get(col, col),
                "importance": round(float(val), 4),
            }
            for col, val in zip(ENGINEERED_FEATURES, norm)
        ],
        key=lambda x: x["importance"],
        reverse=True,
    )


def run_benchmark(
    dataset_path: Path = SAMPLE_DATASET_PATH,
    model_output_path: Path = DEFAULT_MODEL_PATH,
    metrics_output_path: Path = METRICS_PATH,
    benchmark_output_path: Path = BENCHMARK_OUTPUT_PATH,
    random_state: int = 42,
    test_size: float = 0.2,
    regenerate: bool = False,
    use_smote: bool = False,
    save_quality_report: bool = True,
) -> Dict[str, Any]:
    """Run fair benchmarking across all candidate models and persist the selected winner."""
    if regenerate or not dataset_path.exists():
        raw_df = generate_synthetic_winter_dataset(n_samples=6000, seed=random_state, output_path=dataset_path)
    else:
        raw_df = pd.read_csv(dataset_path)

    df, quality_report = clean_and_validate_dataset(raw_df)
    if save_quality_report:
        save_dataset_quality_report(quality_report)

    if "risk_level" not in df.columns:
        if "visibility_m" not in df.columns:
            raise ValueError("Dataset must contain 'risk_level' or 'visibility_m'.")
        df["risk_level"] = df["visibility_m"].apply(classify_visibility_band)

    df = df.dropna(
        subset=[
            "temperature_c",
            "dew_point_c",
            "humidity_pct",
            "wind_speed_kmh",
            "pressure_hpa",
            "hour_of_day",
            "risk_level",
        ]
    ).copy()

    X = engineer_features(df)
    assert_no_leakage(list(X.columns))
    y = df["risk_level"].map(LABEL_TO_IDX).astype(int).to_numpy()

    # Fair stratified train/test split shared identically across every model
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Chronological temporal split (last 20% by timestamp) when timestamps exist
    X_temp_train = y_temp_train = X_temp_test = y_temp_test = None
    if "timestamp" in df.columns:
        ts_order = pd.to_datetime(df["timestamp"], errors="coerce").argsort()
        valid_idx = ts_order[ts_order >= 0]
        if len(valid_idx) >= 100:
            cut = int(len(valid_idx) * (1.0 - test_size))
            tr_idx = valid_idx[:cut]
            te_idx = valid_idx[cut:]
            X_temp_train, y_temp_train = X.iloc[tr_idx], y[tr_idx]
            X_temp_test, y_temp_test = X.iloc[te_idx], y[te_idx]

    candidates = build_candidate_models(random_state=random_state)
    results: List[Dict[str, Any]] = []
    fitted_models: Dict[str, Any] = {}

    for name, est in candidates.items():
        print(f"Benchmarking {name}...")
        res, fitted = _evaluate_single_model(
            name=name,
            model=est,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            X_temp_train=X_temp_train,
            y_temp_train=y_temp_train,
            X_temp_test=X_temp_test,
            y_temp_test=y_temp_test,
            random_state=random_state,
            use_smote=use_smote,
        )
        results.append(res)
        fitted_models[name] = fitted

    # Rank strictly by documented safety-first selection score
    results.sort(key=lambda r: r["selection_score"], reverse=True)
    winner = results[0]
    winner_name = winner["model_name"]
    winner_model = fitted_models[winner_name]

    # Compute baseline SHAP global importances if shap is available & compatible
    shap_summary: Dict[str, Any] = {}
    try:
        from ml.explain import compute_global_shap_summary

        shap_summary = compute_global_shap_summary(
            model=winner_model,
            X_background=X_test.sample(n=min(160, len(X_test)), random_state=random_state),
            feature_columns=ENGINEERED_FEATURES,
        )
    except Exception as exc:
        shap_summary = {"available": False, "method": "unavailable", "error": str(exc)}

    baseline_medians = {col: float(np.median(X_train[col])) for col in ENGINEERED_FEATURES}
    # Store compact background sample for optional SHAP Kernel fallback on non-tree models
    background_sample = X_train.sample(n=min(80, len(X_train)), random_state=random_state).to_dict(orient="list")

    trained_at = datetime.now(timezone.utc).isoformat()
    slug = winner_name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    model_version = f"{slug}-v2.0-{datetime.now(timezone.utc).strftime('%Y%m%d')}"
    data_sources = (
        sorted(df["data_source"].dropna().unique().tolist())
        if "data_source" in df.columns
        else ["unspecified"]
    )
    class_distribution = {lbl: int((df["risk_level"] == lbl).sum()) for lbl in RISK_LABELS}

    # Feature baseline distribution stats for data drift monitoring
    feature_stats = {
        col: {
            "mean": round(float(X_train[col].mean()), 4),
            "std": round(float(X_train[col].std()) or 1.0, 4),
            "median": round(float(X_train[col].median()), 4),
            "p05": round(float(np.percentile(X_train[col], 5)), 4),
            "p95": round(float(np.percentile(X_train[col], 95)), 4),
        }
        for col in ENGINEERED_FEATURES
    }

    metadata = {
        "model_name": winner_name,
        "model_type": type(winner_model).__name__,
        "model_version": model_version,
        "trained_at_utc": trained_at,
        "dataset_path": dataset_path.name,
        "dataset_version": quality_report["dataset_version"],
        "data_quality_summary": {
            "initial_rows": quality_report["initial_rows"],
            "clean_rows": quality_report["clean_rows"],
            "duplicates_removed": quality_report["duplicates_removed"],
            "invalid_timestamps": quality_report["invalid_timestamps"],
            "outliers_flagged": quality_report["outliers_flagged"],
            "geo_mismatches": quality_report["geo_mismatches"],
            "contains_synthetic_data": quality_report["contains_synthetic_data"],
        },
        "smote_applied_on_train_only": bool(use_smote),
        "data_sources": data_sources,
        "total_samples": int(len(df)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "temporal_validation_used": X_temp_test is not None,
        "class_distribution": class_distribution,
        "raw_features": RAW_MODEL_FEATURES,
        "engineered_features": ENGINEERED_FEATURES,
        "selection_weights": SELECTION_WEIGHTS,
        "selection_rationale": (
            f"Selected {winner_name} (score={winner['selection_score']:.4f}) over {len(results)-1} other "
            f"candidates based on HIGH/SEVERE recall ({winner['high_severe_recall_avg']:.3f}), "
            f"Macro F1 ({winner['macro_f1']:.3f}), dangerous fog FNR ({winner['dangerous_fnr']:.3f}), "
            f"5-fold CV Macro F1 ({winner['cv_5fold_macro_f1_mean']:.3f}), and log loss ({winner['log_loss']:.3f})."
        ),
        "leakage_audit_passed": True,
        "visibility_excluded_from_features": True,
        "random_state": random_state,
        "models_compared": [r["model_name"] for r in results],
        "notes": (
            "Measured visibility is strictly excluded from model features to prevent target leakage. "
            "Metrics reflect performance on the bundled synthetic physics-based dataset and are NOT "
            "claims of field-validated real-world meteorological forecasting accuracy."
        ),
    }

    feature_importances = _extract_feature_importances(winner_model)
    lr_row = next((r for r in results if r["model_name"] == "Logistic Regression"), None)

    full_metrics = {
        **winner,
        "baseline_logistic_regression": {
            "accuracy": lr_row["accuracy"] if lr_row else 0.0,
            "macro_f1": lr_row["macro_f1"] if lr_row else 0.0,
            "balanced_accuracy": lr_row["balanced_accuracy"] if lr_row else 0.0,
        },
        "feature_importances": feature_importances,
        "shap_global": shap_summary,
        "feature_stats": feature_stats,
        "metadata": metadata,
    }

    benchmark_report = {
        "generated_at_utc": trained_at,
        "selected_model": winner_name,
        "selected_version": model_version,
        "dataset_version": quality_report["dataset_version"],
        "smote_applied_on_train_only": bool(use_smote),
        "selection_weights": SELECTION_WEIGHTS,
        "selection_rationale": metadata["selection_rationale"],
        "data_sources": data_sources,
        "total_samples": int(len(df)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "temporal_validation_used": X_temp_test is not None,
        "leakage_audit_passed": True,
        "notes": metadata["notes"],
        "leaderboard": results,
    }

    bundle = {
        "model": winner_model,
        "class_labels": RISK_LABELS,
        "raw_features": RAW_MODEL_FEATURES,
        "feature_columns": ENGINEERED_FEATURES,
        "baseline_medians": baseline_medians,
        "background_sample": background_sample,
        "feature_stats": feature_stats,
        "metadata": metadata,
        "metrics": full_metrics,
    }

    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_output_path, compress=3)

    metrics_output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_output_path.write_text(json.dumps(full_metrics, indent=2), encoding="utf-8")

    benchmark_output_path.parent.mkdir(parents=True, exist_ok=True)
    benchmark_output_path.write_text(json.dumps(benchmark_report, indent=2), encoding="utf-8")

    return benchmark_report


def load_benchmark_report() -> Dict[str, Any] | None:
    """Return saved model_benchmark.json if present."""
    if BENCHMARK_OUTPUT_PATH.exists():
        try:
            return json.loads(BENCHMARK_OUTPUT_PATH.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark 6 ML models for FogSense AI.")
    parser.add_argument("--dataset", type=Path, default=SAMPLE_DATASET_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--regenerate", action="store_true")
    parser.add_argument("--use-smote", action="store_true", help="Apply SMOTE strictly inside training folds.")
    args = parser.parse_args()

    report = run_benchmark(
        dataset_path=args.dataset,
        model_output_path=args.output,
        regenerate=args.regenerate,
        use_smote=args.use_smote,
    )
    print("\n=== FogSense AI Multi-Model Benchmark Leaderboard ===")
    for rank, row in enumerate(report["leaderboard"], start=1):
        print(
            f"{rank}. {row['model_name']:<20} | Score={row['selection_score']:.4f} | "
            f"MacroF1={row['macro_f1']:.4f} | Acc={row['accuracy']:.4f} | "
            f"H/S Rec={row['high_severe_recall_avg']:.4f} | DangerFNR={row['dangerous_fnr']:.4f} | "
            f"CV-F1={row['cv_5fold_macro_f1_mean']:.4f} | Train={row['train_time_ms']:.0f}ms"
        )
    print(f"\nWINNER: {report['selected_model']} ({report['selected_version']})")
    print(report["selection_rationale"])


if __name__ == "__main__":
    main()
