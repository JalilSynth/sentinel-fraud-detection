import numpy as np
import pandas as pd

from sentinel.evaluation.cost import CostModel, decision_cost, optimal_threshold
from sentinel.evaluation.drift import psi
from sentinel.evaluation.fairness import group_report, predictive_equality, threshold_at_fpr
from sentinel.evaluation.metrics import accuracy, ranking_metrics, recall_at_fpr


def test_accuracy_is_misleading_under_imbalance():
    y = np.r_[np.zeros(990), np.ones(10)]
    assert accuracy(y, np.zeros(1000)) == 0.99
    assert ranking_metrics(y, np.r_[np.zeros(990), np.ones(10)])["pr_auc"] == 1.0


def test_recall_at_fpr():
    y = np.array([0, 0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.9, 0.8, 0.95])
    assert recall_at_fpr(y, s, 0.0) == 0.5
    assert recall_at_fpr(y, s, 0.25) == 1.0


def test_cost_threshold_prefers_catching_big_frauds():
    rng = np.random.default_rng(0)
    y = (rng.random(5_000) < 0.03).astype(int)
    s = np.clip(y * 0.6 + rng.normal(0.2, 0.15, 5_000), 0, 1)
    amt = np.where(y == 1, 500.0, 50.0)
    cm = CostModel(false_positive_cost=5, true_positive_cost=5)
    t = optimal_threshold(y, s, amt, cm)
    best = decision_cost(y, s, amt, t, cm)
    assert best["total_cost"] <= decision_cost(y, s, amt, 0.5, cm)["total_cost"]
    assert best["savings"] > 0


def test_fairness_report():
    y = np.array([0] * 8 + [1] * 2)
    s = np.array([0.9, 0.1, 0.1, 0.1, 0.9, 0.9, 0.1, 0.1, 0.95, 0.95])
    g = np.array(["a"] * 4 + ["b"] * 4 + ["a", "b"])
    rep = group_report(y, s, g, 0.5).set_index("group")
    assert rep.loc["a", "fpr"] == 0.25 and rep.loc["b", "fpr"] == 0.5
    assert predictive_equality(rep.reset_index()) == 0.5
    assert 0 < threshold_at_fpr(y, s, 0.25) <= 0.9


def test_psi_detects_shift():
    rng = np.random.default_rng(1)
    ref = rng.normal(0, 1, 10_000)
    assert psi(ref, rng.normal(0, 1, 10_000)) < 0.02
    assert psi(ref, rng.normal(1, 1, 10_000)) > 0.25
    assert psi(pd.Series(list("aabb")), pd.Series(list("aaab"))) > 0
