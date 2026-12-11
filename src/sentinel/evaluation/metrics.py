"""Metrics that matter for fraud: ranking quality under heavy imbalance, recall at a fixed
false-positive budget, and money."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve


def recall_at_fpr(y_true, scores, max_fpr: float = 0.01) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores)
    ok = fpr <= max_fpr
    return float(tpr[ok].max()) if ok.any() else 0.0


def ranking_metrics(y_true, scores) -> dict[str, float]:
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    return {
        "pr_auc": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "recall_at_1pct_fpr": recall_at_fpr(y_true, scores, 0.01),
        "recall_at_5pct_fpr": recall_at_fpr(y_true, scores, 0.05),
        "brier": float(brier_score_loss(y_true, np.clip(scores, 0, 1))),
        "base_rate": float(y_true.mean()),
    }


def accuracy(y_true, scores, threshold: float = 0.5) -> float:
    """Included only to show how misleading it is: predicting 'legit' for everything
    already scores 1 - base_rate."""
    return float((np.asarray(y_true) == (np.asarray(scores) >= threshold)).mean())
