"""Cost-based decision threshold.

A blocked or reviewed legitimate transaction costs a fixed amount (analyst time plus customer
friction); a missed fraud costs the transaction amount (chargeback). The threshold is chosen
on the validation period to minimise total cost, then reported once on the test period.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class CostModel:
    false_positive_cost: float = 5.0  # review/friction cost per flagged legit transaction
    fraud_loss_rate: float = 1.0  # share of a missed fraud's amount that is lost
    true_positive_cost: float = 5.0  # a caught fraud still needs a review

    def to_dict(self) -> dict:
        return asdict(self)


def decision_cost(y_true, scores, amounts, threshold: float, cost: CostModel) -> dict[str, float]:
    y = np.asarray(y_true).astype(bool)
    flag = np.asarray(scores) >= threshold
    amt = np.asarray(amounts, dtype=float)
    fp = flag & ~y
    fn = ~flag & y
    tp = flag & y
    total = (
        fp.sum() * cost.false_positive_cost
        + amt[fn].sum() * cost.fraud_loss_rate
        + tp.sum() * cost.true_positive_cost
    )
    no_model = amt[y].sum() * cost.fraud_loss_rate  # approve everything
    return {
        "threshold": float(threshold),
        "total_cost": float(total),
        "cost_without_model": float(no_model),
        "savings": float(no_model - total),
        "savings_pct": float((no_model - total) / no_model) if no_model else 0.0,
        "flag_rate": float(flag.mean()),
        "precision": float(tp.sum() / flag.sum()) if flag.sum() else 0.0,
        "recall": float(tp.sum() / y.sum()) if y.sum() else 0.0,
        "fraud_amount_caught_pct": float(amt[tp].sum() / amt[y].sum()) if y.any() else 0.0,
        "false_positives": int(fp.sum()),
        "missed_frauds": int(fn.sum()),
    }


def optimal_threshold(
    y_true, scores, amounts, cost: CostModel, grid: np.ndarray | None = None
) -> float:
    grid = np.unique(np.quantile(scores, np.linspace(0.5, 0.9999, 400))) if grid is None else grid
    costs = [decision_cost(y_true, scores, amounts, t, cost)["total_cost"] for t in grid]
    return float(grid[int(np.argmin(costs))])
