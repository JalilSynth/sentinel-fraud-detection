"""Feature builder fitted on the training period only.

Everything that learns from data (frequency encodings, categorical vocabularies, the final
column list) is fitted on ``train`` and then applied unchanged to validation, test and
live traffic. This is the fix for v1, which fitted its scaler on the full dataset.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from sentinel.data.ieee_cis import AMOUNT_COL, ID_COL, TARGET, TIME_COL
from sentinel.features.keys import add_keys
from sentinel.features.velocity import add_velocity_features

FREQ_COLS = ("card1", "card2", "addr1", "P_emaildomain", "client_uid")
DROP_COLS = (TARGET, ID_COL, TIME_COL, "client_uid")  # raw time drifts; uid is too sparse


def add_row_features(df: pd.DataFrame) -> pd.DataFrame:
    """Stateless features that depend on the row alone."""
    out = df.copy()
    t = out[TIME_COL].astype(np.int64)
    out["hour"] = ((t // 3_600) % 24).astype(np.float32)
    out["weekday"] = ((t // 86_400) % 7).astype(np.float32)
    amt = out[AMOUNT_COL].astype(np.float64)
    out["amt_log"] = np.log1p(amt).astype(np.float32)
    out["amt_cents"] = np.round(amt - np.floor(amt), 3).astype(np.float32)
    # Normalised D columns: "days since X" -> "day X happened", stable per client.
    day = (t // 86_400).astype(np.float32)
    for d in ("D1", "D4", "D10", "D15"):
        if d in out.columns:
            out[f"{d}n"] = (day - out[d]).astype(np.float32)
    return out


def build_raw_features(df: pd.DataFrame) -> pd.DataFrame:
    """Keys + velocity + row features. Safe to run on the full time-ordered history,
    because velocity only looks backwards in time."""
    return add_row_features(add_velocity_features(add_keys(df)))


@dataclass
class FeatureBuilder:
    freq_maps: dict[str, dict] = field(default_factory=dict)
    categories: dict[str, list[str]] = field(default_factory=dict)
    columns: list[str] = field(default_factory=list)

    def fit(self, train: pd.DataFrame) -> FeatureBuilder:
        for col in FREQ_COLS:
            if col in train.columns:
                vc = train[col].astype("string").value_counts(dropna=True)
                self.freq_maps[col] = (vc / len(train)).astype(np.float32).to_dict()
        for col in train.columns:
            if col in DROP_COLS:
                continue
            if isinstance(train[col].dtype, pd.StringDtype) or train[col].dtype == object:
                self.categories[col] = sorted(train[col].dropna().astype(str).unique().tolist())
        self.columns = list(self._apply(train).columns)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.columns:
            raise RuntimeError("FeatureBuilder is not fitted")
        return self._apply(df).reindex(columns=self.columns)

    def _apply(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        for col, mapping in self.freq_maps.items():
            src = (
                df[col].astype("string") if col in df.columns else pd.Series(pd.NA, index=df.index)
            )
            out[f"{col}_freq"] = src.map(mapping).astype(np.float32)
        for col in df.columns:
            if col in DROP_COLS:
                continue
            if col in self.categories:
                cats = self.categories[col]
                vals = df[col].astype("string")
                vals = vals.where(vals.isin(cats))  # unseen values -> missing
                out[col] = pd.Categorical(vals, categories=cats)
            elif pd.api.types.is_numeric_dtype(df[col]):
                out[col] = df[col].astype(np.float32)
        for col, cats in self.categories.items():  # columns missing at inference time
            if col not in out.columns:
                out[col] = pd.Categorical([None] * len(df), categories=cats)
        return out
