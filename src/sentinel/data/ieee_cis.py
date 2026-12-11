"""Loader for the IEEE-CIS Fraud Detection dataset (Vesta, Kaggle 2019).

Download with the Kaggle CLI after accepting the competition rules:

    kaggle competitions download -c ieee-fraud-detection -p data/raw/ieee-cis
    unzip data/raw/ieee-cis/ieee-fraud-detection.zip -d data/raw/ieee-cis

Only ``train_*`` files carry labels, so every split in this project is carved out of them
by time (see :mod:`sentinel.split`). The Kaggle test set is never used for evaluation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "isFraud"
TIME_COL = "TransactionDT"
ID_COL = "TransactionID"
AMOUNT_COL = "TransactionAmt"

# Columns read as categorical strings. Everything else numeric is downcast to float32.
CATEGORICAL_COLS = [
    "ProductCD",
    "card4",
    "card6",
    "P_emaildomain",
    "R_emaildomain",
    *[f"M{i}" for i in range(1, 10)],
    "DeviceType",
    "DeviceInfo",
    *[f"id_{i}" for i in range(12, 39)],
]


def _read(path: Path) -> pd.DataFrame:
    if path.with_suffix(".parquet").exists():
        return pd.read_parquet(path.with_suffix(".parquet"))
    return pd.read_csv(path)


def _normalise_identity_columns(identity: pd.DataFrame) -> pd.DataFrame:
    # The Kaggle test identity file uses ``id-01``; the train file uses ``id_01``.
    return identity.rename(columns=lambda c: c.replace("id-", "id_"))


def downcast(df: pd.DataFrame) -> pd.DataFrame:
    """Shrink memory: float64 -> float32, object categoricals -> ``category``."""
    out = df.copy()
    for col in out.columns:
        if col in (TARGET, ID_COL, TIME_COL):
            continue
        if col in CATEGORICAL_COLS or out[col].dtype == object:
            out[col] = out[col].astype("string")
        elif pd.api.types.is_float_dtype(out[col]):
            out[col] = out[col].astype(np.float32)
    return out


def load_ieee_cis(data_dir: str | Path, nrows: int | None = None) -> pd.DataFrame:
    """Load and merge ``train_transaction`` with ``train_identity``, sorted by time."""
    data_dir = Path(data_dir)
    tx_path = data_dir / "train_transaction.csv"
    id_path = data_dir / "train_identity.csv"
    if not (tx_path.exists() or tx_path.with_suffix(".parquet").exists()):
        raise FileNotFoundError(
            f"{tx_path} not found. Download IEEE-CIS with the Kaggle CLI "
            "(see sentinel.data.ieee_cis docstring) or run `sentinel synth` for synthetic data."
        )
    tx = _read(tx_path)
    if nrows is not None:
        tx = tx.sort_values(TIME_COL).head(nrows)
    if id_path.exists() or id_path.with_suffix(".parquet").exists():
        identity = _normalise_identity_columns(_read(id_path))
        tx = tx.merge(identity, on=ID_COL, how="left")
    return downcast(tx).sort_values(TIME_COL, kind="stable").reset_index(drop=True)
