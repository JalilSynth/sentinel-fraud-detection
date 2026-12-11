"""Bank Account Fraud (BAF) suite, NeurIPS 2022 (Feedzai).

    kaggle datasets download -d sgpjesus/bank-account-fraud-dataset-neurips-2022 \
        -p data/raw/baf --unzip

Six synthetic-but-realistic variants (``Base.csv``, ``Variant I.csv`` ... ``Variant V.csv``),
1M bank account applications each, with protected attributes (age, income, employment) and a
``month`` column (0-7). The standard protocol trains on months 0-5 and tests on 6-7.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "fraud_bool"
MONTH = "month"
CATEGORICAL = ["payment_type", "employment_status", "housing_status", "source", "device_os"]
PROTECTED = ["customer_age", "income", "employment_status"]


def load_baf(data_dir: str | Path, variant: str = "Base") -> pd.DataFrame:
    path = Path(data_dir) / f"{variant}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; see sentinel.data.baf for the download command")
    df = pd.read_csv(path)
    for c in CATEGORICAL:
        if c in df.columns:
            df[c] = df[c].astype("category")
    return df


def age_group(age: pd.Series) -> pd.Series:
    """BAF paper convention: applicants aged 50+ vs under 50."""
    return np.where(age >= 50, "50+", "<50")


def make_baf_like(n: int = 20_000, seed: int = 3) -> pd.DataFrame:
    """Tiny BAF-shaped frame for tests. Fraud depends partly on age to exercise fairness code."""
    rng = np.random.default_rng(seed)
    age = rng.choice([20, 30, 40, 50, 60, 70], n, p=[0.2, 0.25, 0.22, 0.18, 0.1, 0.05])
    velocity_6h = rng.gamma(2.0, 2_500, n)
    credit = rng.normal(130, 70, n)
    logit = -5.2 + 0.025 * (age - 40) + 0.00012 * velocity_6h - 0.006 * credit
    fraud = rng.random(n) < 1 / (1 + np.exp(-logit))
    return pd.DataFrame(
        {
            TARGET: fraud.astype(int),
            "customer_age": age,
            "income": rng.choice([0.1, 0.3, 0.5, 0.7, 0.9], n),
            "velocity_6h": velocity_6h,
            "credit_risk_score": credit,
            "name_email_similarity": rng.random(n),
            "payment_type": pd.Categorical(rng.choice(["AA", "AB", "AC", "AD"], n)),
            "employment_status": pd.Categorical(rng.choice(["CA", "CB", "CC", "CF"], n)),
            "housing_status": pd.Categorical(rng.choice(["BA", "BB", "BC"], n)),
            "source": pd.Categorical(rng.choice(["INTERNET", "TELEAPP"], n, p=[0.99, 0.01])),
            "device_os": pd.Categorical(rng.choice(["windows", "linux", "macintosh", "other"], n)),
            MONTH: rng.integers(0, 8, n),
        }
    )
