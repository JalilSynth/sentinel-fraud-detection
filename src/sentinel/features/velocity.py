"""Leak-free velocity features, computed the same way offline (batch) and online (streaming).

For every transaction and entity key (card, reconstructed client) we look only at that
entity's *earlier* transactions:

* ``{key}_cnt_{w}`` / ``{key}_amt_sum_{w}``: count and total amount in the trailing window
* ``{key}_secs_since_prev``: time since the previous transaction
* ``{key}_amt_to_mean``: amount divided by the entity's historical mean amount
* ``{key}_n_prev``: number of earlier transactions

The batch version is vectorised with a sort plus ``searchsorted``; the online version keeps a
per-entity buffer. ``tests/test_velocity.py`` checks that both give identical numbers.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from sentinel.features.keys import ENTITY_KEYS, client_uid

WINDOWS: dict[str, int] = {"1h": 3_600, "24h": 86_400, "7d": 7 * 86_400}
_MAX_WINDOW = max(WINDOWS.values())


def velocity_feature_names(keys=ENTITY_KEYS) -> list[str]:
    names = []
    for key in keys:
        for w in WINDOWS:
            names += [f"{key}_cnt_{w}", f"{key}_amt_sum_{w}"]
        names += [f"{key}_secs_since_prev", f"{key}_amt_to_mean", f"{key}_n_prev"]
    return names


def add_velocity_features(
    df: pd.DataFrame,
    keys=ENTITY_KEYS,
    time_col: str = "TransactionDT",
    amount_col: str = "TransactionAmt",
) -> pd.DataFrame:
    """Return a copy of ``df`` (same row order) with velocity columns added."""
    out = df.copy()
    for key in keys:
        if key not in out.columns:
            continue
        feats = _velocity_for_key(out[key], out[time_col], out[amount_col])
        for name, values in feats.items():
            out[f"{key}_{name}"] = values
    return out


def _velocity_for_key(key: pd.Series, t: pd.Series, amt: pd.Series) -> dict[str, np.ndarray]:
    n = len(key)
    codes, _ = pd.factorize(key, use_na_sentinel=True)  # missing key -> -1
    times = t.to_numpy(dtype=np.int64)
    amounts = amt.to_numpy(dtype=np.float64)

    # Stable sort by (entity, time) keeps original order for ties, matching streaming order.
    order = np.lexsort((np.arange(n), times, codes))
    c, ts, a = codes[order], times[order], amounts[order]
    big = int(times.max()) + _MAX_WINDOW + 1
    comp = c.astype(np.int64) * big + ts
    csum = np.concatenate([[0.0], np.cumsum(a)])
    idx = np.arange(n)
    group_start = np.searchsorted(comp, c.astype(np.int64) * big, side="left")
    n_prev = idx - group_start

    res: dict[str, np.ndarray] = {}
    for w_name, w in WINDOWS.items():
        left = np.searchsorted(comp, comp - np.minimum(w, ts), side="left")
        left = np.maximum(left, group_start)
        res[f"cnt_{w_name}"] = (idx - left).astype(np.float32)
        res[f"amt_sum_{w_name}"] = (csum[idx] - csum[left]).astype(np.float32)

    prev_t = np.where(n_prev > 0, ts - np.roll(ts, 1), np.nan)
    hist_mean = np.where(
        n_prev > 0, (csum[idx] - csum[group_start]) / np.maximum(n_prev, 1), np.nan
    )
    res["secs_since_prev"] = prev_t.astype(np.float32)
    res["amt_to_mean"] = (a / hist_mean).astype(np.float32)
    res["n_prev"] = n_prev.astype(np.float32)

    missing = c == -1
    inverse = np.empty(n, dtype=np.int64)
    inverse[order] = idx
    for name, arr in res.items():
        arr = arr.astype(np.float32)
        arr[missing] = np.nan
        res[name] = arr[inverse]
    return res


@dataclass
class _EntityState:
    events: deque = field(default_factory=deque)  # (time, amount) within the largest window
    n: int = 0
    total: float = 0.0
    last_t: int | None = None


class VelocityStore:
    """In-memory streaming feature store. Phase 2 swaps this for Redis with the same API."""

    def __init__(self, keys=ENTITY_KEYS):
        self.keys = tuple(keys)
        self._state: dict[str, dict[str, _EntityState]] = {k: {} for k in self.keys}

    @staticmethod
    def entity_values(tx: dict) -> dict[str, str | None]:
        card1 = tx.get("card1")
        return {
            "card1": None if card1 is None or pd.isna(card1) else str(int(float(card1))),
            "client_uid": client_uid(card1, tx.get("addr1"), tx.get("TransactionDT"), tx.get("D1")),
        }

    def features(self, tx: dict) -> dict[str, float]:
        """Features for ``tx`` from history only (does not record it)."""
        t = int(tx["TransactionDT"])
        amt = float(tx["TransactionAmt"])
        out: dict[str, float] = {}
        ents = self.entity_values(tx)
        for key in self.keys:
            ent = ents.get(key)
            st = self._state[key].get(ent) if ent is not None else None
            if ent is None:
                for name in velocity_feature_names([key]):
                    out[name] = np.nan
                continue
            st = st or _EntityState()
            for w_name, w in WINDOWS.items():
                lo = t - min(w, t)
                in_w = [x for x in st.events if x[0] >= lo]
                out[f"{key}_cnt_{w_name}"] = float(len(in_w))
                out[f"{key}_amt_sum_{w_name}"] = float(sum(x[1] for x in in_w))
            out[f"{key}_secs_since_prev"] = float(t - st.last_t) if st.n else np.nan
            out[f"{key}_amt_to_mean"] = amt / (st.total / st.n) if st.n else np.nan
            out[f"{key}_n_prev"] = float(st.n)
        return out

    def update(self, tx: dict) -> None:
        t = int(tx["TransactionDT"])
        amt = float(tx["TransactionAmt"])
        for key, ent in self.entity_values(tx).items():
            if key not in self.keys or ent is None:
                continue
            st = self._state[key].setdefault(ent, _EntityState())
            st.events.append((t, amt))
            while st.events and st.events[0][0] < t - _MAX_WINDOW:
                st.events.popleft()
            st.n += 1
            st.total += amt
            st.last_t = t

    def score_and_update(self, tx: dict) -> dict[str, float]:
        feats = self.features(tx)
        self.update(tx)
        return feats

    @classmethod
    def from_frame(cls, df: pd.DataFrame, keys=ENTITY_KEYS) -> VelocityStore:
        """Warm-start from history (rows must be in time order)."""
        store = cls(keys)
        cols = ["TransactionDT", "TransactionAmt", "card1", "addr1", "D1"]
        for rec in df[[c for c in cols if c in df.columns]].to_dict("records"):
            store.update(rec)
        return store

    def __len__(self) -> int:
        return sum(len(v) for v in self._state.values())
