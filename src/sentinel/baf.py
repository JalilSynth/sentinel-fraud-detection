"""Fairness and drift study on BAF: LightGBM trained on months 0-5, evaluated on months 6-7
at a 5% global FPR, with predictive equality across age groups and month-over-month PSI."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from sentinel.data.baf import MONTH, TARGET, age_group
from sentinel.evaluation.drift import drift_table, psi
from sentinel.evaluation.fairness import group_report, predictive_equality, threshold_at_fpr
from sentinel.evaluation.metrics import ranking_metrics
from sentinel.models.lgbm import train_lgbm


def run_baf(
    df: pd.DataFrame,
    out_dir: str | Path,
    target_fpr: float = 0.05,
    num_boost_round: int = 2_000,
    drop_protected: bool = False,
) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    feats = [c for c in df.columns if c not in (TARGET, MONTH)]
    if drop_protected:  # "fairness through unawareness", for comparison
        feats = [c for c in feats if c != "customer_age"]

    train = df[df[MONTH] <= 4]
    valid = df[df[MONTH] == 5]
    test = df[df[MONTH] >= 6]
    booster = train_lgbm(
        train[feats],
        train[TARGET],
        valid[feats],
        valid[TARGET],
        {"num_leaves": 31, "learning_rate": 0.05},
        num_boost_round,
        100,
    )
    s_va = booster.predict(valid[feats], num_iteration=booster.best_iteration)
    s_te = booster.predict(test[feats], num_iteration=booster.best_iteration)

    thr = threshold_at_fpr(valid[TARGET], s_va, target_fpr)  # chosen on valid, applied to test
    groups = age_group(test["customer_age"])
    report = group_report(test[TARGET], s_te, groups, thr)

    monthly = [
        {
            "month": int(m),
            "score_psi_vs_train": psi(
                booster.predict(train[feats].sample(min(len(train), 20_000), random_state=0)),
                booster.predict(part[feats]),
            ),
        }
        for m, part in df.groupby(MONTH)
    ]
    drift = drift_table(train[feats].select_dtypes("number"), test[feats].select_dtypes("number"))

    result = {
        "target_fpr": target_fpr,
        "threshold": thr,
        "drop_protected": drop_protected,
        "test": ranking_metrics(test[TARGET], s_te),
        "fairness_by_age": report.to_dict("records"),
        "predictive_equality_age": predictive_equality(report),
        "score_drift_by_month": monthly,
    }
    (out / "baf_metrics.json").write_text(json.dumps(result, indent=2, default=float))
    drift.to_csv(out / "baf_feature_drift.csv", index=False)
    return result
