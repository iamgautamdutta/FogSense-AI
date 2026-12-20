"""SHAP-based Explainable AI module for FogSense AI with graceful fallback.

Uses `shap.TreeExplainer` for compatible tree models (Random Forest, XGBoost,
Decision Tree) and cleanly falls back to local median-perturbation sensitivity
for non-tree / unsupported models (SVM, Logistic Regression, sklearn GBC).

Never presents feature attributions as proof of real-world causation.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from ml.preprocessing import FEATURE_LABELS, RISK_LABELS, _humanize_factor, explain_single_prediction

logger = logging.getLogger(__name__)

# Pure Hindi (Devanagari) labels for bilingual Explainable AI outputs
FEATURE_LABELS_HI: Dict[str, str] = {
    "temperature_c": "तापमान (°C)",
    "dew_point_c": "ओस बिंदु (°C)",
    "humidity_pct": "सापेक्ष आर्द्रता (%)",
    "wind_speed_kmh": "हवा की गति (km/h)",
    "pressure_hpa": "वायुमंडलीय दबाव (hPa)",
    "dew_point_depression_c": "तापमान और ओस बिंदु का अंतर",
    "stagnation_index": "वायु ठहराव सूचकांक",
    "vapour_pressure_deficit_hpa": "वाष्प दाब कमी",
    "pressure_anomaly_hpa": "दबाव विचलन",
    "cooling_window": "रात और सुबह की ठंडक अवधि",
    "hour_sin": "दिन का समय",
    "hour_cos": "दिन का समय",
    "winter_peak": "सर्दियों का चरम मौसम (दिसंबर–जनवरी)",
}

RISK_LABELS_HI: Dict[str, str] = {
    "LOW RISK": "कम जोखिम",
    "MODERATE RISK": "मध्यम जोखिम",
    "HIGH RISK": "उच्च जोखिम",
    "SEVERE RISK": "गंभीर जोखिम",
}


def _enrich_factors_hi(factors: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Attach pure Hindi (Devanagari) label and summary to each factor dict."""
    enriched: List[Dict[str, Any]] = []
    for f in factors:
        col = str(f.get("feature", ""))
        label_hi = FEATURE_LABELS_HI.get(col, str(f.get("label", col)))
        val = f.get("value")
        direction = f.get("direction", "neutral")
        if direction == "increases":
            summary_hi = f"{label_hi} ({val}) कोहरे के जोखिम को बढ़ाने में योगदान देता है।"
        elif direction == "decreases":
            summary_hi = f"{label_hi} ({val}) कोहरे के जोखिम को कम रखने में सहायक है।"
        else:
            summary_hi = f"{label_hi} ({val}) सामान्य शीतकालीन स्तर के आसपास है; इसका प्रभाव सीमित है।"
        enriched.append({**f, "label_hi": label_hi, "summary_hi": summary_hi})
    return enriched


def _unwrap_estimator(model: Any) -> Tuple[Any, bool]:
    """Return base estimator and whether it is inside a Pipeline."""
    if isinstance(model, Pipeline):
        return model.named_steps.get("clf", model), True
    return model, False


def _is_tree_shap_compatible(estimator: Any) -> bool:
    """Return True for tree models supported reliably by shap.TreeExplainer."""
    cls_name = type(estimator).__name__
    return cls_name in {
        "RandomForestClassifier",
        "ExtraTreesClassifier",
        "DecisionTreeClassifier",
        "XGBClassifier",
        "LGBMClassifier",
    }


def _extract_class_shap_values(shap_vals: Any, class_idx: int, n_features: int) -> np.ndarray:
    """Normalize SHAP output shapes across SHAP versions (list vs 3D array)."""
    if isinstance(shap_vals, list):
        arr = np.asarray(shap_vals[class_idx], dtype=float)
        return arr[0] if arr.ndim == 2 else arr
    arr = np.asarray(shap_vals, dtype=float)
    if arr.ndim == 3:
        # Shape: (samples, features, classes) OR (classes, samples, features)
        if arr.shape[1] == n_features:
            return arr[0, :, class_idx]
        if arr.shape[2] == n_features:
            return arr[class_idx, 0, :]
    if arr.ndim == 2:
        return arr[0]
    return arr.reshape(-1)[:n_features]


def explain_with_shap(
    model: Any,
    feature_row: pd.DataFrame,
    baseline_medians: Dict[str, float],
    predicted_class_idx: int,
    top_k: int = 6,
) -> Dict[str, Any]:
    """Compute local SHAP explanations for a single prediction, falling back gracefully."""
    pred_label = RISK_LABELS[predicted_class_idx] if 0 <= predicted_class_idx < len(RISK_LABELS) else "this tier"
    is_low_risk = predicted_class_idx == 0
    est, in_pipeline = _unwrap_estimator(model)

    if not in_pipeline and _is_tree_shap_compatible(est):
        try:
            import shap

            explainer = shap.TreeExplainer(est)
            raw_sv = explainer.shap_values(feature_row)
            class_sv = _extract_class_shap_values(raw_sv, predicted_class_idx, len(feature_row.columns))

            # Build structured explanation rows
            items: List[Tuple[float, Dict[str, Any]]] = []
            for col, sv_val in zip(feature_row.columns, class_sv):
                if col in {"hour_sin", "hour_cos"}:
                    continue
                actual_val = float(feature_row.iloc[0][col])
                med_val = float(baseline_medians.get(col, actual_val))
                contrib = float(sv_val)
                if abs(contrib) < 0.002:
                    direction = "neutral"
                elif is_low_risk:
                    direction = "decreases" if contrib > 0 else "increases"
                else:
                    direction = "increases" if contrib > 0 else "decreases"

                items.append(
                    (
                        abs(contrib),
                        {
                            "feature": col,
                            "label": FEATURE_LABELS.get(col, col),
                            "value": round(actual_val, 2),
                            "baseline_median": round(med_val, 2),
                            "shap_value": round(contrib, 4),
                            "probability_delta": round(contrib, 4),
                            "impact_pct": round(contrib * 100.0, 1),
                            "direction": direction,
                            "predicted_class": pred_label,
                            "summary": _humanize_factor(col, actual_val, med_val, contrib, pred_label, is_low_risk),
                        },
                    )
                )
            items.sort(key=lambda x: x[0], reverse=True)
            top_factors = _enrich_factors_hi([x[1] for x in items[:top_k]])
            return {
                "method": "shap_tree_explainer",
                "shap_available": True,
                "factors": top_factors,
                "narrative": build_natural_language_explanation(pred_label, top_factors),
                "narrative_hi": build_natural_language_explanation_hi(pred_label, top_factors),
                "disclaimer": "SHAP attributions show model contribution on these inputs, not proof of physical causation.",
                "disclaimer_hi": "ये मान केवल इस मॉडल के इनपुट योगदान को दर्शाते हैं, भौतिक कारण का प्रमाण नहीं हैं।",
            }
        except Exception as exc:
            logger.debug("SHAP TreeExplainer failed; using perturbation fallback: %s", exc)

    # Graceful fallback for SVM / LogisticRegression / sklearn GBC or SHAP runtime errors
    fallback_factors = _enrich_factors_hi(
        explain_single_prediction(
            model=model,
            feature_row=feature_row,
            baseline_medians=baseline_medians,
            predicted_class_idx=predicted_class_idx,
            top_k=top_k,
        )
    )
    return {
        "method": "local_perturbation_fallback",
        "shap_available": False,
        "factors": fallback_factors,
        "narrative": build_natural_language_explanation(pred_label, fallback_factors),
        "narrative_hi": build_natural_language_explanation_hi(pred_label, fallback_factors),
        "disclaimer": "Local sensitivity shows how shifting each input to the training median changes predicted probability.",
        "disclaimer_hi": "स्थानीय संवेदनशीलता दर्शाती है कि प्रत्येक इनपुट को सामान्य स्तर पर ले जाने से अनुमान की संभावना कैसे बदलती है।",
    }


def compute_global_shap_summary(
    model: Any,
    X_background: pd.DataFrame,
    feature_columns: List[str],
) -> Dict[str, Any]:
    """Compute global mean |SHAP| feature importance across a representative sample."""
    est, in_pipeline = _unwrap_estimator(model)
    if in_pipeline or not _is_tree_shap_compatible(est):
        return {
            "available": False,
            "method": "unsupported_for_tree_explainer",
            "importances": [],
        }

    try:
        import shap

        explainer = shap.TreeExplainer(est)
        raw_sv = explainer.shap_values(X_background)
        n_feat = len(feature_columns)

        if isinstance(raw_sv, list):
            # Average absolute SHAP across all 4 classes & samples
            mean_abs = np.mean([np.mean(np.abs(np.asarray(c, dtype=float)), axis=0) for c in raw_sv], axis=0)
        else:
            arr = np.asarray(raw_sv, dtype=float)
            if arr.ndim == 3:
                if arr.shape[1] == n_feat:
                    mean_abs = np.mean(np.abs(arr), axis=(0, 2))
                else:
                    mean_abs = np.mean(np.abs(arr), axis=(0, 1))
            else:
                mean_abs = np.mean(np.abs(arr), axis=0)

        total = float(np.sum(mean_abs)) or 1.0
        rows = sorted(
            [
                {
                    "feature": col,
                    "label": FEATURE_LABELS.get(col, col),
                    "mean_abs_shap": round(float(val), 4),
                    "share_pct": round(float(val / total * 100.0), 2),
                }
                for col, val in zip(feature_columns, mean_abs)
            ],
            key=lambda x: x["mean_abs_shap"],
            reverse=True,
        )
        return {
            "available": True,
            "method": "shap_tree_explainer",
            "sample_size": int(len(X_background)),
            "importances": rows,
        }
    except Exception as exc:
        logger.warning("Global SHAP summary failed: %s", exc)
        return {"available": False, "method": "error", "error": str(exc), "importances": []}


def build_natural_language_explanation(risk_label: str, factors: List[Dict[str, Any]]) -> str:
    """Summarize the top drivers in calm, plain natural language."""
    if not factors:
        return f"Predicted fog risk is {risk_label}."
    top = factors[:3]
    names = [str(f.get("label", f.get("feature", ""))).split(" (")[0].lower() for f in top]
    if risk_label in {"HIGH RISK", "SEVERE RISK"}:
        return (
            f"Fog risk is {risk_label} primarily driven by {', '.join(names[:-1])} and {names[-1]} "
            f"(model attribution, not proof of causation)."
            if len(names) >= 2
            else f"Fog risk is {risk_label} primarily driven by {names[0]}."
        )
    if risk_label == "MODERATE RISK":
        return (
            f"Fog risk is MODERATE — mixed signals from {', '.join(names[:2])} suggest watchful driving "
            f"for localized patches."
            if len(names) >= 2
            else f"Fog risk is MODERATE based mainly on {names[0]}."
        )
    return (
        f"Fog risk is LOW, supported mainly by favorable {', '.join(names[:-1])} and {names[-1]} readings."
        if len(names) >= 2
        else f"Fog risk is LOW, supported mainly by {names[0]}."
    )


def build_natural_language_explanation_hi(risk_label: str, factors: List[Dict[str, Any]]) -> str:
    """Summarize top model drivers in clear pure Hindi (Devanagari)."""
    risk_hi = RISK_LABELS_HI.get(risk_label, risk_label)
    if not factors:
        return f"कोहरे का अनुमानित जोखिम {risk_hi} है।"
    top = factors[:3]
    names_hi = [
        str(f.get("label_hi") or FEATURE_LABELS_HI.get(str(f.get("feature", "")), str(f.get("label", "")))).split(" (")[0]
        for f in top
    ]
    joined = ", ".join(names_hi[:-1]) + " और " + names_hi[-1] if len(names_hi) >= 2 else names_hi[0]
    if risk_label in {"HIGH RISK", "SEVERE RISK"}:
        return f"कोहरे का जोखिम {risk_hi} है, जिसका मुख्य कारण {joined} है (यह मॉडल का योगदान है, भौतिक कारण का प्रमाण नहीं)।"
    if risk_label == "MODERATE RISK":
        return f"कोहरे का जोखिम {risk_hi} है — {joined} के मिले-जुले संकेत हैं, इसलिए सतर्क होकर यात्रा करें।"
    return f"कोहरे का जोखिम {risk_hi} है, जिसे मुख्य रूप से अनुकूल {joined} का समर्थन मिला है।"
