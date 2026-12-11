"""Out-of-time splits.

Fraud patterns drift and labels arrive late, so a random split overstates performance. We
train on the past, tune on the following period and report once on the most recent period,
with an optional gap between them to mimic label delay (chargebacks take weeks).
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

DAY = 86_400


@dataclass(frozen=True)
class Split:
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame

    def summary(self, target: str) -> dict[str, dict[str, float]]:
        out = {}
        for name in ("train", "valid", "test"):
            part = getattr(self, name)
            out[name] = {"rows": int(len(part)), "fraud_rate": float(part[target].mean())}
        return out


def temporal_split(
    df: pd.DataFrame,
    time_col: str,
    valid_frac: float = 0.15,
    test_frac: float = 0.15,
    gap_days: float = 0.0,
) -> Split:
    """Split by time quantiles; rows inside a gap are dropped from every part."""
    if not 0 < valid_frac < 1 or not 0 < test_frac < 1 or valid_frac + test_frac >= 1:
        raise ValueError("valid_frac and test_frac must be in (0, 1) and sum to less than 1")
    t = df[time_col]
    t_valid = t.quantile(1 - valid_frac - test_frac)
    t_test = t.quantile(1 - test_frac)
    gap = gap_days * DAY
    train = df[t < t_valid - gap]
    valid = df[(t >= t_valid) & (t < t_test - gap)]
    test = df[t >= t_test]
    if min(len(train), len(valid), len(test)) == 0:
        raise ValueError("A split is empty; lower gap_days or change the fractions")
    return Split(train=train, valid=valid, test=test)
