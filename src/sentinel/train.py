"""End-to-end training: features -> out-of-time split -> champion vs baseline -> cost
threshold -> explanations -> artifacts (+ optional MLflow run)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd

from sentinel import __version__, tracking
from sentinel.data.ieee_cis import AMOUNT_COL, TARGET, TIME_COL
from sentinel.evaluation.cost import CostModel, decision_cost, optimal_threshold
from sentinel.evaluation.drift import drift_table
from sentinel.evaluation.metrics import accuracy, ranking_metrics
from sentinel.features.pipeline import FeatureBuilder, build_raw_features
from sentinel.features.velocity import VelocityStore
from sentinel.models.lgbm import (
    global_importance,
    predict_baseline,
    train_baseline,
    train_lgbm,
)
from sentinel.split import temporal_split


@dataclass
class TrainConfig:
    valid_frac: float = 0.15
    test_frac: float = 0.15
    gap_days: float = 7.0
    cost: CostModel = CostModel()
    lgbm_params: dict | None = None
    num_boost_round: int = 3_000
    early_stopping_rounds: int = 200
    dataset_name: str = "IEEE-CIS"
    mlflow: bool | None = None


def train(df: pd.DataFrame, out_dir: str | Path, cfg: TrainConfig | None = None) -> dict:
    cfg = cfg or TrainConfig()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    df = df.sort_values(TIME_COL, kind="stable").reset_index(drop=True)
    feats = build_raw_features(df)
    split = temporal_split(feats, TIME_COL, cfg.valid_frac, cfg.test_frac, cfg.gap_days)

    fb = FeatureBuilder().fit(split.train)
    X_tr, X_va, X_te = (fb.transform(p) for p in (split.train, split.valid, split.test))
    y_tr, y_va, y_te = (p[TARGET].to_numpy() for p in (split.train, split.valid, split.test))

    booster = train_lgbm(
        X_tr, y_tr, X_va, y_va, cfg.lgbm_params, cfg.num_boost_round, cfg.early_stopping_rounds
    )
    baseline = train_baseline(X_tr, y_tr)

    s_va = booster.predict(X_va, num_iteration=booster.best_iteration)
    s_te = booster.predict(X_te, num_iteration=booster.best_iteration)
    b_te = predict_baseline(baseline, X_te)

    thr = optimal_threshold(y_va, s_va, split.valid[AMOUNT_COL], cfg.cost)
    metrics = {
        "version": __version__,
        "dataset": cfg.dataset_name,
        "split": split.summary(TARGET),
        "gap_days": cfg.gap_days,
        "n_features": len(fb.columns),
        "best_iteration": booster.best_iteration,
        "champion": {
            "model": "LightGBM",
            "valid": ranking_metrics(y_va, s_va),
            "test": ranking_metrics(y_te, s_te),
        },
        "baseline": {"model": "LogisticRegression", "test": ranking_metrics(y_te, b_te)},
        "accuracy_illusion": {
            "always_legit_accuracy": float(1 - y_te.mean()),
            "champion_accuracy_at_0.5": accuracy(y_te, s_te, 0.5),
        },
        "cost_model": cfg.cost.to_dict(),
        "decision": {
            "threshold": thr,
            "test_at_cost_threshold": decision_cost(
                y_te, s_te, split.test[AMOUNT_COL], thr, cfg.cost
            ),
            "test_at_0.5": decision_cost(y_te, s_te, split.test[AMOUNT_COL], 0.5, cfg.cost),
        },
        "train_seconds": round(time.time() - t0, 1),
    }

    sample = X_te.sample(min(len(X_te), 5_000), random_state=0)
    importance = global_importance(booster, sample)
    drift = drift_table(X_tr.select_dtypes("number"), X_te.select_dtypes("number"), top=15)
    drift = pd.concat(
        [drift, pd.DataFrame([{"feature": "__score__", "psi": _score_psi(booster, X_tr, s_te)}])],
        ignore_index=True,
    )

    booster.save_model(str(out / "model.txt"), num_iteration=booster.best_iteration)
    joblib.dump(fb, out / "feature_builder.joblib")
    joblib.dump(VelocityStore.from_frame(df), out / "velocity_store.joblib")
    importance.to_csv(out / "global_importance.csv", index=False)
    drift.to_csv(out / "drift_train_vs_test.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "model_card.md").write_text(render_model_card(metrics, importance))

    with tracking.run(f"lgbm-{cfg.dataset_name}", cfg.mlflow) as active:
        flat = {f"test_{k}": v for k, v in metrics["champion"]["test"].items()}
        flat["test_savings_pct"] = metrics["decision"]["test_at_cost_threshold"]["savings_pct"]
        tracking.log(active, {"threshold": thr, "gap_days": cfg.gap_days}, flat, out)
    return metrics


def _score_psi(booster, X_tr, s_te) -> float:
    from sentinel.evaluation.drift import psi

    s_tr = booster.predict(X_tr.sample(min(len(X_tr), 20_000), random_state=0))
    return psi(s_tr, s_te)


def render_model_card(m: dict, importance: pd.DataFrame) -> str:
    te, base = m["champion"]["test"], m["baseline"]["test"]
    dec = m["decision"]["test_at_cost_threshold"]
    top = "\n".join(
        f"| {r.feature} | {r.mean_abs_shap:.4f} |" for r in importance.head(10).itertuples()
    )
    return f"""# Model card: Sentinel fraud scorer ({m["dataset"]})

Generated by `sentinel train`, version {m["version"]}.

## Data and split
Out-of-time split with a {m["gap_days"]}-day gap: train {m["split"]["train"]["rows"]:,} rows,
valid {m["split"]["valid"]["rows"]:,}, test {m["split"]["test"]["rows"]:,}.
Test fraud rate: {m["split"]["test"]["fraud_rate"]:.2%}. Features: {m["n_features"]}.

## Test-period results
| Metric | LightGBM | Logistic baseline |
| --- | --- | --- |
| PR-AUC | {te["pr_auc"]:.4f} | {base["pr_auc"]:.4f} |
| ROC-AUC | {te["roc_auc"]:.4f} | {base["roc_auc"]:.4f} |
| Recall @ 1% FPR | {te["recall_at_1pct_fpr"]:.3f} | {base["recall_at_1pct_fpr"]:.3f} |
| Recall @ 5% FPR | {te["recall_at_5pct_fpr"]:.3f} | {base["recall_at_5pct_fpr"]:.3f} |

Always predicting "legit" scores {m["accuracy_illusion"]["always_legit_accuracy"]:.2%}
accuracy, which is why accuracy is not reported as a headline metric.

## Decision policy
Threshold {dec["threshold"]:.4f}, chosen on the validation period to minimise cost
(false positive ${m["cost_model"]["false_positive_cost"]}, missed fraud = its amount).
On test it flags {dec["flag_rate"]:.2%} of transactions, catches {dec["recall"]:.1%} of frauds
({dec["fraud_amount_caught_pct"]:.1%} of fraud dollars) at {dec["precision"]:.1%} precision and
cuts fraud cost by {dec["savings_pct"]:.1%} against approving everything.

## Top drivers (mean |SHAP| on test)
| Feature | Mean abs SHAP |
| --- | --- |
{top}

## Limitations
- IEEE-CIS features are anonymised; reason codes name engineered or masked columns.
- Labels follow Vesta's chargeback rule (a card is labelled after a reported fraud), so some
  "legit" rows are unlabelled fraud.
- Fairness is evaluated separately on BAF (`sentinel train-baf`), which has protected attributes.
"""
