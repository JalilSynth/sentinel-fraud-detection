"""Population Stability Index (PSI) for feature and score drift.

Rule of thumb: PSI < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 investigate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def psi(reference, current, bins: int = 10, eps: float = 1e-6) -> float:
    ref = pd.Series(reference)
    cur = pd.Series(current)
    if not pd.api.types.is_numeric_dtype(ref):
        p = ref.astype(str).value_counts(normalize=True)
        q = cur.astype(str).value_counts(normalize=True).reindex(p.index, fill_value=0)
    else:
        ref, cur = ref.dropna().astype(float), cur.dropna().astype(float)
        if ref.empty or cur.empty:
            return float("nan")
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
        if len(edges) < 2:
            return 0.0
        edges[0], edges[-1] = -np.inf, np.inf
        p = pd.Series(np.histogram(ref, edges)[0] / len(ref))
        q = pd.Series(np.histogram(cur, edges)[0] / len(cur))
    p, q = p.to_numpy() + eps, q.to_numpy() + eps
    return float(np.sum((q - p) * np.log(q / p)))


def drift_table(
    reference: pd.DataFrame, current: pd.DataFrame, top: int | None = 20
) -> pd.DataFrame:
    rows = [
        {"feature": c, "psi": psi(reference[c], current[c])}
        for c in reference.columns
        if c in current.columns
    ]
    out = pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
    out["status"] = pd.cut(
        out["psi"], [-np.inf, 0.1, 0.25, np.inf], labels=["stable", "moderate", "investigate"]
    )
    return out.head(top) if top else out
