"""Anti-money-laundering models on AMLworld: does graph context help?

Two LightGBM models are trained on the same out-of-time split (60/20/20 by time, the split
used in the AMLworld paper):

* ``edge_only``:  what a row-by-row model sees (amount, currency, format, time, banks)
* ``graph``:      the same plus leak-free graph features (fan-in/out, pass-through, 2-cycles)

AMLworld results are usually reported as minority-class F1, so the threshold is chosen on the
validation period to maximise F1 and reported once on the test period, together with PR-AUC
and recall per laundering typology. The GNN in :mod:`sentinel.graph.gnn` is trained on Kaggle
GPU and compared against these numbers.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from sentinel import __version__
from sentinel.evaluation.metrics import ranking_metrics
from sentinel.graph.amlworld import TARGET
from sentinel.graph.features import ALL_FEATURES, EDGE_FEATURES, build_features
from sentinel.models.lgbm import global_importance, train_lgbm
from sentinel.split import temporal_split

AML_PARAMS = {"num_leaves": 63, "min_child_samples": 20, "learning_rate": 0.05}


@dataclass
class AmlConfig:
    valid_frac: float = 0.2
    test_frac: float = 0.2
    num_boost_round: int = 2_000
    early_stopping_rounds: int = 100
    dataset_name: str = "AMLworld HI-Small"


def best_f1_threshold(y, scores) -> tuple[float, float]:
    p, r, t = precision_recall_curve(y, scores)
    f1 = np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0)[:-1]
    if len(t) == 0:
        return 0.5, 0.0
    i = int(np.argmax(f1))
    return float(t[i]), float(f1[i])


def f1_report(y, scores, threshold: float) -> dict[str, float]:
    y = np.asarray(y).astype(bool)
    flag = np.asarray(scores) >= threshold
    tp, fp, fn = int((flag & y).sum()), int((flag & ~y).sum()), int((~flag & y).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {
        "threshold": float(threshold),
        "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        "precision": prec,
        "recall": rec,
        "alerts": int(flag.sum()),
        "true_positives": tp,
    }


def recall_by_pattern(test: pd.DataFrame, scores, threshold: float) -> dict[str, float]:
    if "pattern" not in test:
        return {}
    flag = pd.Series(np.asarray(scores) >= threshold, index=test.index)
    bad = test[TARGET] == 1
    out = {}
    for pat, grp in flag[bad].groupby(test.loc[bad, "pattern"].astype(str), observed=True):
        if pat != "nan":
            out[pat] = round(float(grp.mean()), 4)
    return dict(sorted(out.items()))


def train_aml(edges: pd.DataFrame, out_dir: str | Path, cfg: AmlConfig | None = None) -> dict:
    cfg = cfg or AmlConfig()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    edges = edges.sort_values("ts", kind="stable").reset_index(drop=True)
    X = build_features(edges)
    data = pd.concat([edges, X.add_prefix("f__")], axis=1)
    split = temporal_split(data, "ts", cfg.valid_frac, cfg.test_frac, gap_days=0)
    parts = {k: getattr(split, k) for k in ("train", "valid", "test")}
    ys = {k: v[TARGET].to_numpy() for k, v in parts.items()}

    metrics: dict = {
        "version": __version__,
        "dataset": cfg.dataset_name,
        "config": asdict(cfg),
        "split": split.summary(TARGET),
        "n_accounts": int(
            pd.concat([edges["src"].astype(str), edges["dst"].astype(str)]).nunique()
        ),
        "models": {},
    }
    boosters = {}
    for name, cols in (("edge_only", EDGE_FEATURES), ("graph", ALL_FEATURES)):
        Xs = {k: v[[f"f__{c}" for c in cols]].set_axis(cols, axis=1) for k, v in parts.items()}
        booster = train_lgbm(
            Xs["train"],
            ys["train"],
            Xs["valid"],
            ys["valid"],
            AML_PARAMS,
            cfg.num_boost_round,
            cfg.early_stopping_rounds,
        )
        s_va = booster.predict(Xs["valid"], num_iteration=booster.best_iteration)
        s_te = booster.predict(Xs["test"], num_iteration=booster.best_iteration)
        thr, _ = best_f1_threshold(ys["valid"], s_va)
        metrics["models"][name] = {
            "features": len(cols),
            "best_iteration": int(booster.best_iteration or 0),
            "valid": f1_report(ys["valid"], s_va, thr),
            "test": {**f1_report(ys["test"], s_te, thr), **ranking_metrics(ys["test"], s_te)},
            "test_recall_by_pattern": recall_by_pattern(parts["test"], s_te, thr),
        }
        boosters[name] = (booster, Xs, thr)

    booster, Xs, thr = boosters["graph"]
    booster.save_model(str(out / "model.txt"), num_iteration=booster.best_iteration)
    sample = Xs["valid"].sample(min(5_000, len(Xs["valid"])), random_state=0)
    imp = global_importance(booster, sample)
    imp.to_csv(out / "global_importance.csv", index=False)
    metrics["top_features"] = imp.head(10).to_dict("records")
    metrics["threshold"] = thr
    metrics["feature_names"] = ALL_FEATURES
    metrics["train_seconds"] = round(time.time() - t0, 1)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    (out / "model_card.md").write_text(model_card(metrics))
    return metrics


def model_card(m: dict) -> str:
    e, g = m["models"]["edge_only"]["test"], m["models"]["graph"]["test"]
    rows = [
        ("Minority-class F1", "f1"),
        ("Precision", "precision"),
        ("Recall", "recall"),
        ("PR-AUC", "pr_auc"),
        ("Recall at 1% FPR", "recall_at_1pct_fpr"),
    ]
    table = "\n".join(f"| {label} | {e[k]:.4f} | {g[k]:.4f} |" for label, k in rows)
    pats = m["models"]["graph"]["test_recall_by_pattern"]
    pats_e = m["models"]["edge_only"]["test_recall_by_pattern"]
    pat_table = "\n".join(
        f"| {p} | {pats_e.get(p, float('nan')):.2f} | {r:.2f} |" for p, r in pats.items()
    )
    top = "\n".join(f"- `{r['feature']}` ({r['mean_abs_shap']:.3f})" for r in m["top_features"])
    s = m["split"]
    return f"""# Sentinel AML model card ({m["dataset"]})

Version {m["version"]}. LightGBM on transfers, with and without leak-free graph features.
Out-of-time split: train {s["train"]["rows"]:,} / valid {s["valid"]["rows"]:,} / test
{s["test"]["rows"]:,} transfers ({m["n_accounts"]:,} accounts); laundering rate in test
{s["test"]["fraud_rate"]:.3%}. Threshold chosen on validation to maximise F1
({m["threshold"]:.4f}), reported once on test.

| Test metric | Edge features only | + Graph features |
| --- | --- | --- |
{table}

## Recall by laundering typology (test)

| Typology | Edge only | + Graph |
| --- | --- | --- |
{pat_table}

## Top drivers (mean absolute SHAP, graph model)

{top}

## Limits

- AMLworld is synthetic. It is the best public labelled laundering graph, but real banks see
  only their own customers' side of most transfers.
- Account-level graph features are computed from past transfers only; the GNN
  (`notebooks/04_kaggle_gnn_pna_amlworld.py`) learns multi-hop structure instead.
"""
