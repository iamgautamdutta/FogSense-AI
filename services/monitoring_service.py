"""Data freshness, missing-data quality, and basic distribution drift monitoring.

Honest engineering rule:
- Never claims model accuracy degradation without ground-truth visibility labels.
- Never claims statistically significant drift when recent sample count is small (<10).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from ml.predict import load_model_bundle, load_saved_metrics
from services.history_service import list_predictions


def _compute_age_minutes(iso_ts: Any) -> float | None:
    if not iso_ts:
        return None
    try:
        dt = datetime.fromisoformat(str(iso_ts).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return round(max(0.0, (datetime.now(timezone.utc) - dt).total_seconds() / 60.0), 1)
    except Exception:
        return None


def compute_monitoring_report(weather_snapshots: List[Dict[str, Any]] | None = None) -> Dict[str, Any]:
    """Build operational freshness, quality, and weather distribution shift report."""
    metrics = load_saved_metrics() or {}
    meta = metrics.get("metadata", {})
    history = list_predictions(limit=200)

    # Prediction history freshness & missingness
    last_pred_ts = history[0].get("timestamp") if history else None
    pred_age_min = _compute_age_minutes(last_pred_ts)

    missing_vis_count = sum(1 for r in history if r.get("measured_visibility_m") is None)
    missing_vis_pct = round(missing_vis_count / len(history) * 100.0, 1) if history else 0.0

    # Weather feed status
    live_weather_ok = 0
    demo_weather_count = 0
    last_weather_ts = None
    if weather_snapshots:
        for w in weather_snapshots:
            if w.get("is_live"):
                live_weather_ok += 1
            elif w.get("source") == "demo_sample":
                demo_weather_count += 1
            ts = w.get("fetched_at") or w.get("observed_at")
            if ts and (last_weather_ts is None or str(ts) > str(last_weather_ts)):
                last_weather_ts = ts

    weather_status = (
        "LIVE WEATHER"
        if live_weather_ok > 0
        else ("DEMO MODE" if demo_weather_count > 0 else "NOT CHECKED")
    )

    # Distribution shift check (z-shift of recent mean vs training baseline mean)
    drift_rows: List[Dict[str, Any]] = []
    baseline_stats = {}
    try:
        bundle = load_model_bundle()
        baseline_stats = bundle.get("feature_stats", {}) or metrics.get("feature_stats", {})
    except Exception:
        baseline_stats = metrics.get("feature_stats", {})

    input_rows = [r.get("inputs") or {} for r in history if isinstance(r.get("inputs"), dict)]
    recent_df = pd.DataFrame(input_rows) if input_rows else pd.DataFrame()
    enough_samples = len(recent_df) >= 10

    for feat in ["temperature_c", "humidity_pct", "wind_speed_kmh", "pressure_hpa", "dew_point_c"]:
        b = baseline_stats.get(feat)
        if not b or feat not in recent_df.columns:
            continue
        vals = pd.to_numeric(recent_df[feat], errors="coerce").dropna()
        if vals.empty:
            continue
        rec_mean = float(vals.mean())
        base_mean = float(b["mean"])
        base_std = max(float(b["std"]), 0.01)
        z_shift = round((rec_mean - base_mean) / base_std, 2)
        if not enough_samples:
            flag = "Insufficient Data"
        elif abs(z_shift) >= 1.5:
            flag = "Shift Observed"
        elif abs(z_shift) >= 0.8:
            flag = "Mild Shift"
        else:
            flag = "Stable"
        drift_rows.append(
            {
                "Feature": feat,
                "Training Mean": round(base_mean, 2),
                "Training Std": round(base_std, 2),
                "Recent Mean": round(rec_mean, 2),
                "Mean Shift (z)": z_shift,
                "Sample Count": int(len(vals)),
                "Status": flag,
            }
        )

    return {
        "weather_api_status": weather_status,
        "live_weather_cities": live_weather_ok,
        "demo_weather_cities": demo_weather_count,
        "last_weather_update_utc": last_weather_ts,
        "last_weather_age_min": _compute_age_minutes(last_weather_ts),
        "last_prediction_utc": last_pred_ts,
        "last_prediction_age_min": pred_age_min,
        "prediction_records_checked": len(history),
        "missing_visibility_pct": missing_vis_pct,
        "model_name": meta.get("model_name", "Random Forest"),
        "model_version": meta.get("model_version", "unknown"),
        "model_trained_at_utc": meta.get("trained_at_utc"),
        "enough_samples_for_drift": enough_samples,
        "drift_rows": drift_rows,
        "honest_caveat": (
            "Distribution shift checks compare recent prediction inputs against the synthetic training baseline. "
            "Real-world accuracy degradation CANNOT be measured without verified ground-truth visibility observations."
        ),
    }
