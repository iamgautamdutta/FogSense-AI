"""Evaluation utilities for FogSense AI fog severity classifier."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)

from ml.preprocessing import RISK_LABELS


def evaluate_classifier(
    model,
    X_test,
    y_test,
    class_labels: List[str] = RISK_LABELS,
) -> Dict[str, Any]:
    """Evaluate a trained multiclass classifier on a held-out test set."""
    label_indices = list(range(len(class_labels)))
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)

    acc = float(accuracy_score(y_test, y_pred))
    bal_acc = float(balanced_accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
    m_logloss = float(log_loss(y_test, y_proba, labels=label_indices))
    cm = confusion_matrix(y_test, y_pred, labels=label_indices)

    report = classification_report(
        y_test,
        y_pred,
        labels=label_indices,
        target_names=class_labels,
        output_dict=True,
        zero_division=0,
    )

    # Confidence calibration summary: average max probability on correct vs wrong predictions
    max_probs = np.max(y_proba, axis=1)
    correct_mask = np.asarray(y_pred) == np.asarray(y_test)
    avg_conf_correct = float(max_probs[correct_mask].mean()) if correct_mask.any() else 0.0
    avg_conf_wrong = float(max_probs[~correct_mask].mean()) if (~correct_mask).any() else 0.0

    # Adjacent-or-exact accuracy (important for ordinal risk levels!)
    ordinal_diff = np.abs(np.asarray(y_pred) - np.asarray(y_test))
    within_one_tier_acc = float((ordinal_diff <= 1).mean())

    per_class = {
        label: {
            "precision": round(float(report[label]["precision"]), 4),
            "recall": round(float(report[label]["recall"]), 4),
            "f1_score": round(float(report[label]["f1-score"]), 4),
            "support": int(report[label]["support"]),
        }
        for label in class_labels
    }

    return {
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "within_one_tier_accuracy": round(within_one_tier_acc, 4),
        "log_loss": round(m_logloss, 4),
        "mean_confidence_correct": round(avg_conf_correct, 4),
        "mean_confidence_incorrect": round(avg_conf_wrong, 4),
        "confusion_matrix": cm.tolist(),
        "class_labels": class_labels,
        "per_class": per_class,
        "test_samples": int(len(y_test)),
    }
