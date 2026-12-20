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

from ml.data_pipeline import VERIFIED_OBSERVED_SOURCES, extract_verified_visibility_observations
from ml.predict import load_model_bundle, load_saved_metrics
from services.history_service import list_predictions


def compute_psi(reference: np.ndarray, current: np.ndarray, bins: int = 8) -> float:
    """Compute Population Stability Index (PSI) between reference and recent numeric samples."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) < 5 or len(cur) < 5:
        return 0.0
    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_pct = np.histogram(ref, bins=edges)[0] / len(ref)
    cur_pct = np.histogram(cur, bins=edges)[0] / len(cur)
    eps = 1e-4
    ref_pct = np.clip(ref_pct, eps, 1.0)
    cur_pct = np.clip(cur_pct, eps, 1.0)
    return round(float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))), 4)


def compute_ks_statistic(reference: np.ndarray, current: np.ndarray) -> float:
    """Compute two-sample Kolmogorov-Smirnov (KS) statistic without requiring scipy."""
    ref = np.sort(np.asarray(reference, dtype=float))
    cur = np.sort(np.asarray(current, dtype=float))
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return 0.0
    all_vals = np.concatenate([ref, cur])
    cdf_ref = np.searchsorted(ref, all_vals, side="right") / len(ref)
    cdf_cur = np.searchsorted(cur, all_vals, side="right") / len(cur)
    return round(float(np.max(np.abs(cdf_ref - cdf_cur))), 4)


def check_retraining_eligibility(
    candidate_df: pd.DataFrame,
    min_verified_rows: int = 200,
) -> Dict[str, Any]:
    """Gate automatic retraining strictly on verified observed visibility labels.

    NEVER allows retraining on synthetic, demo, forecast, or model-predicted labels.
    """
    verified = extract_verified_visibility_observations(candidate_df)
    n_verified = int(len(verified))
    n_total = int(len(candidate_df))
    n_rejected = n_total - n_verified
    eligible = n_verified >= min_verified_rows
    return {
        "eligible_for_retraining": eligible,
        "total_rows_submitted": n_total,
        "verified_observed_rows": n_verified,
        "rejected_unverified_rows": n_rejected,
        "min_required_verified_rows": int(min_verified_rows),
        "reason": (
            f"Eligible: {n_verified} verified observed rows meet minimum ({min_verified_rows})."
            if eligible
            else (
                f"Retraining blocked: only {n_verified} verified observed rows "
                f"(need >= {min_verified_rows}; {n_rejected} synthetic/forecast/unverified rows excluded)."
            )
        ),
    }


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

    # Distribution shift check (z-shift + PSI + KS-stat vs training baseline)
    drift_rows: List[Dict[str, Any]] = []
    baseline_stats = {}
    background_sample: Dict[str, List[float]] = {}
    try:
        bundle = load_model_bundle()
        baseline_stats = bundle.get("feature_stats", {}) or metrics.get("feature_stats", {})
        background_sample = bundle.get("background_sample", {}) or {}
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
        ref_arr = np.asarray(background_sample.get(feat, []), dtype=float)
        psi_val = compute_psi(ref_arr, vals.to_numpy(dtype=float)) if len(ref_arr) >= 5 else None
        ks_val = compute_ks_statistic(ref_arr, vals.to_numpy(dtype=float)) if len(ref_arr) >= 5 else None
        if not enough_samples:
            flag = "Insufficient Data"
        elif (psi_val is not None and psi_val >= 0.25) or abs(z_shift) >= 1.5:
            flag = "Shift Observed"
        elif (psi_val is not None and psi_val >= 0.1) or abs(z_shift) >= 0.8:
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
                "PSI": psi_val,
                "KS Stat": ks_val,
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
