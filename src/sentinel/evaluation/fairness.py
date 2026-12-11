"""Group fairness for fraud models.

Follows the Bank Account Fraud (BAF) benchmark protocol (Jesus et al., NeurIPS 2022): fix the
threshold that gives a global false-positive rate (5% by default), then compare FPR across
groups. *Predictive equality* is the ratio of the lowest to the highest group FPR; 1.0 is
parity, and values under 0.8 are a common red flag.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def threshold_at_fpr(y_true, scores, target_fpr: float = 0.05) -> float:
    neg = np.sort(np.asarray(scores)[np.asarray(y_true) == 0])
    if len(neg) == 0:
        raise ValueError("No negatives to set an FPR threshold")
    return float(np.quantile(neg, 1 - target_fpr))


def group_report(y_true, scores, groups, threshold: float) -> pd.DataFrame:
    df = pd.DataFrame({"y": np.asarray(y_true), "s": np.asarray(scores), "g": np.asarray(groups)})
    df["flag"] = df["s"] >= threshold
    rows = []
    for g, part in df.groupby("g", observed=True):
        neg, pos = part[part["y"] == 0], part[part["y"] == 1]
        rows.append(
            {
                "group": g,
                "n": len(part),
                "fraud_rate": part["y"].mean(),
                "fpr": neg["flag"].mean() if len(neg) else np.nan,
                "tpr": pos["flag"].mean() if len(pos) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def predictive_equality(report: pd.DataFrame) -> float:
    fpr = report["fpr"].dropna()
    return float(fpr.min() / fpr.max()) if len(fpr) and fpr.max() > 0 else 1.0
