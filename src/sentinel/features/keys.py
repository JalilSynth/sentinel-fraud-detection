"""Entity keys used for behavioural (velocity) features.

``client_uid`` is the well-known IEEE-CIS reconstruction of a card holder: card1 + addr1 +
the day the card was first seen (transaction day minus D1, the days since first use).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ENTITY_KEYS = ("card1", "client_uid")


def _fmt(x) -> str | None:
    if x is None or (isinstance(x, float) and np.isnan(x)) or x is pd.NA:
        return None
    if isinstance(x, float) and x.is_integer():
        return str(int(x))
    return str(x)


def client_uid(card1, addr1, transaction_dt, d1) -> str | None:
    """Scalar version, shared by the online store so offline and online keys match."""
    parts = [_fmt(card1), _fmt(addr1)]
    if d1 is None or pd.isna(d1) or transaction_dt is None or pd.isna(transaction_dt):
        return None
    parts.append(str(int(np.floor(float(transaction_dt) / 86_400) - float(d1))))
    if any(p is None for p in parts):
        return None
    return "_".join(parts)


def add_keys(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if {"card1", "addr1", "D1"}.issubset(out.columns):
        out["client_uid"] = [
            client_uid(c, a, t, d)
            for c, a, t, d in zip(
                out["card1"], out["addr1"], out["TransactionDT"], out["D1"], strict=True
            )
        ]
        out["client_uid"] = out["client_uid"].astype("string")
    return out
