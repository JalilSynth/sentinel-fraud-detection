"""Loads training artifacts and scores single transactions with live velocity features."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import joblib
import lightgbm as lgb
import pandas as pd

from sentinel.features.keys import add_keys
from sentinel.features.pipeline import add_row_features
from sentinel.models.lgbm import reason_codes


class Predictor:
    def __init__(self, artifacts_dir: str | Path):
        d = Path(artifacts_dir)
        self.booster = lgb.Booster(model_file=str(d / "model.txt"))
        self.builder = joblib.load(d / "feature_builder.joblib")
        store_path = d / "velocity_store.joblib"
        if store_path.exists():
            self.store = joblib.load(store_path)
        else:
            from sentinel.features.velocity import VelocityStore

            self.store = VelocityStore()
        self.metrics = json.loads((d / "metrics.json").read_text())
        self.threshold = float(self.metrics["decision"]["threshold"])
        self._lock = threading.Lock()

    def score(self, tx: dict, update_history: bool = True, top_k: int = 5) -> dict:
        with self._lock:
            vel = self.store.score_and_update(tx) if update_history else self.store.features(tx)
        row = pd.DataFrame([{**tx, **vel}])
        for col in self.builder.categories:
            if col in row.columns:
                row[col] = row[col].astype("string")
        X = self.builder.transform(add_row_features(add_keys(row)))
        prob = float(self.booster.predict(X)[0])
        return {
            "fraud_probability": round(prob, 6),
            "decision": "review" if prob >= self.threshold else "approve",
            "threshold": self.threshold,
            "reasons": reason_codes(self.booster, X, top_k)[0],
            "velocity": {k: (None if pd.isna(v) else v) for k, v in vel.items()},
        }
