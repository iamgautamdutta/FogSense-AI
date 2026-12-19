"""Amazon SageMaker Script Mode entrypoint for training the FogSense AI model.

Usage with SageMaker Python SDK:
    from sagemaker.sklearn import SKLearn
    estimator = SKLearn(
        entry_point="sagemaker_train.py",
        source_dir="infrastructure",
        role=role_arn,
        instance_type="ml.m5.large",
        framework_version="1.2-1",
    )
    estimator.fit({"training": "s3://<bucket>/data/sample_weather.csv"})
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

RISK_LABELS = ["LOW RISK", "MODERATE RISK", "HIGH RISK", "SEVERE RISK"]
LABEL_TO_IDX = {lbl: idx for idx, lbl in enumerate(RISK_LABELS)}


def _engineer(df: pd.DataFrame) -> pd.DataFrame:
    temp = pd.to_numeric(df["temperature_c"])
    dew = np.minimum(pd.to_numeric(df["dew_point_c"]), temp)
    rh = pd.to_numeric(df["humidity_pct"]).clip(1.0, 100.0)
    wind = pd.to_numeric(df["wind_speed_kmh"]).clip(lower=0.0)
    pres = pd.to_numeric(df["pressure_hpa"])
    hour = pd.to_numeric(df["hour_of_day"]) % 24.0
    month = pd.to_numeric(df.get("month", pd.Series(12, index=df.index))).clip(1, 12)

    es = 6.112 * np.exp((17.67 * temp) / (temp + 243.5))
    ea = 6.112 * np.exp((17.67 * dew) / (dew + 243.5))
    angle = 2.0 * np.pi * (hour / 24.0)

    return pd.DataFrame(
        {
            "temperature_c": temp,
            "dew_point_c": dew,
            "humidity_pct": rh,
            "wind_speed_kmh": wind,
            "pressure_hpa": pres,
            "dew_point_depression_c": (temp - dew).clip(lower=0.0),
            "stagnation_index": (rh / 100.0) / (1.0 + wind / 5.0),
            "vapour_pressure_deficit_hpa": np.maximum(0.0, es - ea),
            "pressure_anomaly_hpa": pres - 1015.0,
            "cooling_window": ((hour >= 21.0) | (hour <= 9.0)).astype(float),
            "hour_sin": np.sin(angle),
            "hour_cos": np.cos(angle),
            "winter_peak": month.isin([12, 1]).astype(float),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-estimators", type=int, default=260)
    parser.add_argument("--max-depth", type=int, default=16)
    parser.add_argument("--model-dir", type=str, default=os.environ.get("SM_MODEL_DIR", "./models"))
    parser.add_argument("--train", type=str, default=os.environ.get("SM_CHANNEL_TRAINING", "./data"))
    args = parser.parse_args()

    csv_files = list(Path(args.train).glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV dataset found in {args.train}")
    df = pd.read_csv(csv_files[0])

    X = _engineer(df)
    y = df["risk_level"].map(LABEL_TO_IDX).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    model = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, preds)),
        "macro_f1": float(f1_score(y_test, preds, average="macro")),
    }
    print("SageMaker training metrics:", json.dumps(metrics))

    out_dir = Path(args.model_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": model,
        "class_labels": RISK_LABELS,
        "feature_columns": list(X.columns),
        "baseline_medians": {c: float(X_train[c].median()) for c in X.columns},
        "metrics": metrics,
    }
    joblib.dump(bundle, out_dir / "fog_model.joblib", compress=3)


if __name__ == "__main__":
    main()
