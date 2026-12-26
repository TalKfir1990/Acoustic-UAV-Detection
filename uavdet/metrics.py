"""Detection metrics and their 95% confidence intervals.

The positive class is always the presence of an aircraft. Proportions use the
Wilson score interval; the AUC uses the standard error of Hanley and McNeil.
"""

from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import roc_auc_score

Z95 = 1.959963984540054


def wilson_interval(successes: int, total: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if total == 0:
        return (float("nan"), float("nan"))
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def hanley_mcneil_se(auc: float, n_pos: int, n_neg: int) -> float:
    """Standard error of the AUC (Hanley and McNeil, 1982)."""
    if n_pos == 0 or n_neg == 0 or math.isnan(auc):
        return float("nan")
    q1 = auc / (2.0 - auc)
    q2 = 2.0 * auc * auc / (1.0 + auc)
    var = (auc * (1 - auc) + (n_pos - 1) * (q1 - auc * auc) + (n_neg - 1) * (q2 - auc * auc)) / (n_pos * n_neg)
    return math.sqrt(max(var, 0.0))


def _proportion(successes: int, total: int) -> dict:
    low, high = wilson_interval(successes, total)
    value = successes / total if total else float("nan")
    return {"value": value, "ci_low": low, "ci_high": high}


def evaluate(y_true, y_pred, score=None) -> dict:
    """Compute all reported metrics for one model on one test set.

    y_true, y_pred : 1 = aircraft, 0 = background.
    score          : continuous output, higher = more aircraft-like (for the AUC).
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    n_pos, n_neg = tp + fn, fp + tn

    accuracy = _proportion(tp + tn, n_pos + n_neg)
    precision = _proportion(tp, tp + fp)
    recall = _proportion(tp, n_pos)
    fpr = _proportion(fp, n_neg)
    p, r = precision["value"], recall["value"]
    f1 = 2 * p * r / (p + r) if (tp > 0) else 0.0

    result = {
        "n_test": n_pos + n_neg, "n_aircraft": n_pos, "n_background": n_neg,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "accuracy": accuracy["value"], "accuracy_ci_low": accuracy["ci_low"], "accuracy_ci_high": accuracy["ci_high"],
        "precision": precision["value"], "precision_ci_low": precision["ci_low"],
        "precision_ci_high": precision["ci_high"],
        "recall": recall["value"], "recall_ci_low": recall["ci_low"], "recall_ci_high": recall["ci_high"],
        "f1": f1,
        "fpr": fpr["value"], "fpr_ci_low": fpr["ci_low"], "fpr_ci_high": fpr["ci_high"],
        "auc": float("nan"), "auc_ci_low": float("nan"), "auc_ci_high": float("nan"),
    }
    if score is not None and n_pos > 0 and n_neg > 0:
        auc = float(roc_auc_score(y_true, np.asarray(score, dtype=float)))
        se = hanley_mcneil_se(auc, n_pos, n_neg)
        result.update(auc=auc, auc_ci_low=max(0.0, auc - Z95 * se), auc_ci_high=min(1.0, auc + Z95 * se))
    return result
