"""Real-time AML scoring: transfer in -> online graph features -> model -> alert out.

``StreamScorer`` reads transfers from a bus topic, gets the account's history from the
feature store (Redis in production, in-memory for the demo), scores the transfer with the
LightGBM graph model trained by ``sentinel aml-train`` and publishes an alert with reason
codes when the score crosses the threshold chosen on validation. Features come from the same
definitions as training (``tests/test_graph_features.py`` checks batch == stream), so there is
no training/serving skew.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from sentinel import monitoring
from sentinel.graph.features import ALL_FEATURES, edge_features
from sentinel.models.lgbm import reason_codes


class AmlModel:
    def __init__(self, artifacts: str | Path):
        art = Path(artifacts)
        self.booster = lgb.Booster(model_file=str(art / "model.txt"))
        meta = json.loads((art / "metrics.json").read_text())
        self.threshold = float(meta["threshold"])
        self.features = meta.get("feature_names", ALL_FEATURES)

    def frame(self, tx: dict, graph_feats: dict[str, float]) -> pd.DataFrame:
        row = pd.DataFrame([tx])
        ef = edge_features(row)
        for k, v in graph_feats.items():
            ef[k] = np.float32(v)
        return ef[self.features]

    def score(self, tx: dict, graph_feats: dict[str, float]) -> tuple[float, pd.DataFrame]:
        X = self.frame(tx, graph_feats)
        return float(self.booster.predict(X)[0]), X


class StreamScorer:
    def __init__(
        self, model: AmlModel, store, bus=None, alerts_topic: str = "alerts", top_k: int = 5
    ):
        self.model, self.store, self.bus = model, store, bus
        self.alerts_topic, self.top_k = alerts_topic, top_k
        self.stats = {"scored": 0, "alerts": 0, "latency_ms_sum": 0.0}

    def process(self, tx: dict) -> dict:
        t0 = time.perf_counter()
        feats = self.store.features(tx)
        score, X = self.model.score(tx, feats)
        self.store.update(tx)
        is_alert = score >= self.model.threshold
        result = {
            "edge_id": tx.get("edge_id"),
            "ts": tx["ts"],
            "src": tx["src"],
            "dst": tx["dst"],
            "amount_usd": round(float(tx["amount_usd"]), 2),
            "score": round(score, 6),
            "decision": "alert" if is_alert else "pass",
        }
        if is_alert:
            result["reasons"] = reason_codes(self.model.booster, X, self.top_k)[0]
            result["context"] = {
                k: (None if pd.isna(v) else round(float(v), 3))
                for k, v in feats.items()
                if k
                in (
                    "src_in_amt_24h",
                    "src_out_distinct",
                    "dst_in_distinct",
                    "src_passthrough_24h",
                    "reverse_n_prev",
                    "pair_n_prev",
                )
            }
            if self.bus is not None:
                self.bus.publish(self.alerts_topic, result, key=str(tx["src"]))
            self.stats["alerts"] += 1
        self.stats["scored"] += 1
        elapsed = time.perf_counter() - t0
        monitoring.record_score(score, result["decision"], elapsed)
        result["latency_ms"] = round(elapsed * 1_000, 3)
        self.stats["latency_ms_sum"] += result["latency_ms"]
        return result

    def run(self, transactions: Iterable[dict], on_result=None) -> dict:
        for tx in transactions:
            r = self.process(tx)
            if on_result:
                on_result(r)
        return self.summary()

    def summary(self) -> dict:
        n = max(self.stats["scored"], 1)
        return {
            "scored": self.stats["scored"],
            "alerts": self.stats["alerts"],
            "alert_rate": self.stats["alerts"] / n,
            "mean_latency_ms": round(self.stats["latency_ms_sum"] / n, 3),
        }


def replay(
    bus,
    transactions: Iterable[dict],
    topic: str = "transactions",
    rate: float | None = None,
    limit: int | None = None,
) -> int:
    """Publish transfers in stream order; ``rate`` = messages per second (None = max speed)."""
    n = 0
    t_start = time.perf_counter()
    for tx in transactions:
        if limit is not None and n >= limit:
            break
        bus.publish(topic, tx, key=str(tx["src"]))
        n += 1
        if rate:
            ahead = n / rate - (time.perf_counter() - t_start)
            if ahead > 0:
                time.sleep(ahead)
    bus.flush()
    return n
