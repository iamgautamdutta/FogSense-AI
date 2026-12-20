"""Optional separate visibility regression experiment (meters).

IMPORTANT INTEGRITY RULES:
- Trains on `log1p(visibility_m)` using ONLY anti-leakage meteorological features
  (NEVER `visibility_m` or `risk_level`).
- Any output from this module MUST be labeled `model_estimated_visibility_m`
  with `is_measured_visibility = False`.
- Never replaces or impersonates measured station visibility.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import MODELS_DIR, SAMPLE_DATASET_PATH
from ml.data_pipeline import VERIFIED_OBSERVED_SOURCES, load_historical_observations
from ml.preprocessing import ENGINEERED_FEATURES, assert_no_leakage, engineer_features

VIS_MODEL_PATH = MODELS_DIR / "visibility_regressor.joblib"
VIS_REPORT_PATH = MODELS_DIR / "visibility_regression_report.json"


def train_visibility_regressor(
    dataset_path: Path = SAMPLE_DATASET_PATH,
    min_samples: int = 100,
    random_state: int = 42,
    save_artifacts: bool = True,
) -> Dict[str, Any]:
    """Train & evaluate an experimental log-visibility regressor on non-leaky features."""
    df, quality_report = load_historical_observations(dataset_path)
    if "visibility_m" not in df.columns:
        return {"ok": False, "reason": "Dataset has no visibility_m column."}

    valid = df.dropna(subset=["visibility_m"]).copy()
    valid["visibility_m"] = pd.to_numeric(valid["visibility_m"], errors="coerce")
    valid = valid.dropna(subset=["visibility_m"])
    valid = valid[valid["visibility_m"] >= 0]

    if len(valid) < min_samples:
        return {
            "ok": False,
            "reason": f"Insufficient labelled visibility rows ({len(valid)} < {min_samples}).",
        }

    X = engineer_features(valid)
    assert_no_leakage(list(X.columns))
    y_m = valid["visibility_m"].to_numpy(dtype=float)
    y_log = np.log1p(y_m)

    X_train, X_test, y_train_log, y_test_log, _, y_test_m = train_test_split(
        X, y_log, y_m, test_size=0.2, random_state=random_state
    )

    model = RandomForestRegressor(
        n_estimators=180,
        max_depth=14,
        min_samples_leaf=3,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train_log)

    pred_log = model.predict(X_test)
    pred_m = np.clip(np.expm1(pred_log), 0.0, 50000.0)

    # Chronological temporal check when timestamps exist
    temporal_mae_m: Optional[float] = None
    temporal_rmse_m: Optional[float] = None
    if "timestamp" in valid.columns and len(valid) >= 120:
        order = pd.to_datetime(valid["timestamp"], errors="coerce").argsort()
        order = order[order >= 0]
        cut = int(len(order) * 0.8)
        if len(order) - cut >= 20:
            tr_i, te_i = order[:cut], order[cut:]
            t_model = RandomForestRegressor(
                n_estimators=120, max_depth=14, min_samples_leaf=3, random_state=random_state, n_jobs=-1
            )
            t_model.fit(X.iloc[tr_i], y_log[tr_i])
            t_pred_m = np.clip(np.expm1(t_model.predict(X.iloc[te_i])), 0.0, 50000.0)
            temporal_mae_m = round(float(mean_absolute_error(y_m[te_i], t_pred_m)), 1)
            temporal_rmse_m = round(float(np.sqrt(mean_squared_error(y_m[te_i], t_pred_m))), 1)

    sources = sorted(valid["data_source"].dropna().astype(str).unique().tolist()) if "data_source" in valid.columns else []
    only_verified_observed = bool(sources) and all(s in VERIFIED_OBSERVED_SOURCES for s in sources)

    report: Dict[str, Any] = {
        "ok": True,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_type": "RandomForestRegressor(target=log1p(visibility_m))",
        "prediction_kind": "model_estimated_visibility_m",
        "is_measured_visibility": False,
        "dataset_version": quality_report["dataset_version"],
        "data_sources": sources,
        "real_world_verified_only": only_verified_observed,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "leakage_audit_passed": True,
        "metrics_random_split": {
            "log_r2": round(float(r2_score(y_test_log, pred_log)), 4),
            "log_rmse": round(float(np.sqrt(mean_squared_error(y_test_log, pred_log))), 4),
            "rmse_meters": round(float(np.sqrt(mean_squared_error(y_test_m, pred_m))), 1),
            "mae_meters": round(float(mean_absolute_error(y_test_m, pred_m)), 1),
            "median_ae_meters": round(float(median_absolute_error(y_test_m, pred_m)), 1),
        },
        "metrics_chronological_split": {
            "rmse_meters": temporal_rmse_m,
            "mae_meters": temporal_mae_m,
        },
        "notes": (
            "Experimental visibility estimate ONLY. NEVER display as measured visibility. "
            + (
                "Metrics reflect real observed visibility."
                if only_verified_observed
                else "Metrics reflect synthetic physics-based data, NOT real-world field validation."
            )
        ),
    }

    if save_artifacts:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": model,
                "feature_columns": ENGINEERED_FEATURES,
                "target_transform": "log1p",
                "metadata": report,
            },
            VIS_MODEL_PATH,
            compress=3,
        )
        VIS_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def main() -> None:
    report = train_visibility_regressor()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
