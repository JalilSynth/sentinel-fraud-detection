"""Loader for IBM AMLworld (Altman et al., NeurIPS 2023 Datasets and Benchmarks).

AMLworld is a synthetic but realistic world of banks, companies and people in which a small
share of transfers belongs to money-laundering attempts. Every laundering attempt follows one
of eight typologies (fan-out, fan-in, cycle, scatter-gather, gather-scatter, stack, bipartite,
random), which ``*_Patterns.txt`` lists transfer by transfer.

Get it from Kaggle (no GPU needed to download):

    kaggle datasets download -d ealtman2019/ibm-transactions-for-anti-money-laundering-aml \\
        -p data/raw/amlworld --unzip

We use ``HI-Small_Trans.csv`` (about 5M transfers, 515k accounts, 1 in 980 laundering) and its
``HI-Small_Patterns.txt``. The same code reads the larger HI/LI-Medium/Large files.

Everything downstream works on one tidy edge table, one row per transfer, sorted by time:

=================  ==========================================================================
``edge_id``        position in time order (0..E-1), the stream order used everywhere
``ts``             Unix seconds (AMLworld has minute resolution, so ties are common)
``src`` / ``dst``  account ids ``"{bank}_{account}"`` (categorical with shared categories)
``src_bank`` ...   bank ids, amounts, currencies and payment format as in the raw file
``amount_usd``     amount paid converted with a fixed rate table (only used for scaling)
``is_laundering``  0/1 label
``pattern``        typology of the laundering attempt, if the patterns file was given
=================  ==========================================================================
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "is_laundering"

RAW_COLUMNS = [
    "Timestamp",
    "From Bank",
    "From Account",
    "To Bank",
    "To Account",
    "Amount Received",
    "Receiving Currency",
    "Amount Paid",
    "Payment Currency",
    "Payment Format",
    "Is Laundering",
]

PAYMENT_FORMATS = ["ACH", "Bitcoin", "Cash", "Cheque", "Credit Card", "Reinvestment", "Wire"]

# Approximate USD value of one unit. AMLworld uses fixed exchange rates; these are only used to
# put amounts on a common scale for windowed sums, never as a label or a target.
USD_RATES: dict[str, float] = {
    "US Dollar": 1.0,
    "Euro": 1.17,
    "UK Pound": 1.31,
    "Swiss Franc": 1.07,
    "Canadian Dollar": 0.73,
    "Australian Dollar": 0.66,
    "Yuan": 0.14,
    "Yen": 0.0067,
    "Rupee": 0.012,
    "Ruble": 0.012,
    "Shekel": 0.29,
    "Mexican Peso": 0.054,
    "Saudi Riyal": 0.27,
    "Brazil Real": 0.18,
    "Bitcoin": 11_000.0,
}
CURRENCIES = list(USD_RATES)

PATTERNS = [
    "FAN-OUT",
    "FAN-IN",
    "CYCLE",
    "SCATTER-GATHER",
    "GATHER-SCATTER",
    "STACK",
    "BIPARTITE",
    "RANDOM",
]

_TS_FORMAT = "%Y/%m/%d %H:%M"


def account_id(bank, account) -> pd.Series:
    """``"{bank}_{account}"``. Bank ids are numeric but zero-padded in some files, so they are
    normalised (``"012"`` and ``"12"`` are the same bank)."""
    b = pd.Series(bank).astype(str).str.strip().str.lstrip("0").replace("", "0")
    return b + "_" + pd.Series(account).astype(str).str.strip()


def tidy_transactions(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn raw AMLworld rows (``RAW_COLUMNS`` order) into the tidy edge table."""
    raw = raw.copy()
    raw.columns = RAW_COLUMNS[: raw.shape[1]]
    ts = pd.to_datetime(raw["Timestamp"], format=_TS_FORMAT)
    src = account_id(raw["From Bank"].to_numpy(), raw["From Account"].to_numpy())
    dst = account_id(raw["To Bank"].to_numpy(), raw["To Account"].to_numpy())
    accounts = pd.Index(pd.unique(np.concatenate([src.to_numpy(), dst.to_numpy()])))
    pay_cur = raw["Payment Currency"].astype(str).to_numpy()
    df = pd.DataFrame(
        {
            "ts": ts.astype("datetime64[s]").astype("int64").to_numpy(),
            "src": pd.Categorical(src, categories=accounts),
            "dst": pd.Categorical(dst, categories=accounts),
            "src_bank": pd.to_numeric(raw["From Bank"], errors="coerce").astype("Int64"),
            "dst_bank": pd.to_numeric(raw["To Bank"], errors="coerce").astype("Int64"),
            "amount_paid": raw["Amount Paid"].astype("float64").to_numpy(),
            "pay_currency": pd.Categorical(pay_cur, categories=CURRENCIES),
            "amount_received": raw["Amount Received"].astype("float64").to_numpy(),
            "recv_currency": pd.Categorical(
                raw["Receiving Currency"].astype(str), categories=CURRENCIES
            ),
            "payment_format": pd.Categorical(
                raw["Payment Format"].astype(str), categories=PAYMENT_FORMATS
            ),
            TARGET: raw["Is Laundering"].astype("int8").to_numpy(),
        }
    )
    rate = pd.Series(pay_cur).map(USD_RATES).fillna(1.0).to_numpy()
    df["amount_usd"] = df["amount_paid"].to_numpy() * rate
    df = df.sort_values("ts", kind="stable").reset_index(drop=True)
    df.insert(0, "edge_id", np.arange(len(df), dtype=np.int64))
    return df


def load_amlworld(
    trans_path: str | Path,
    patterns_path: str | Path | None = None,
    nrows: int | None = None,
) -> pd.DataFrame:
    """Read ``*_Trans.csv`` (and optionally ``*_Patterns.txt``) into the tidy edge table.

    ``nrows`` keeps the earliest rows of the file, which is roughly the earliest period.
    """
    raw = pd.read_csv(
        trans_path,
        nrows=nrows,
        dtype={"From Bank": str, "Account": str, "To Bank": str, "Account.1": str},
    )
    df = tidy_transactions(raw)
    if patterns_path is not None and Path(patterns_path).exists():
        df = attach_patterns(df, parse_patterns(patterns_path))
    return df


_BEGIN = re.compile(r"BEGIN LAUNDERING ATTEMPT\s*-\s*([A-Z\-]+)")


def parse_patterns(path: str | Path) -> pd.DataFrame:
    """Parse ``*_Patterns.txt`` into one row per laundering transfer with its attempt id and
    typology (``pattern``)."""
    rows: list[list[str]] = []
    attempt, pattern = -1, None
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            m = _BEGIN.match(line)
            if m:
                attempt += 1
                pattern = m.group(1).rstrip("-:")
                continue
            if line.startswith("END LAUNDERING ATTEMPT"):
                pattern = None
                continue
            if pattern is not None:
                rows.append([*line.split(",")[: len(RAW_COLUMNS)], pattern, attempt])
    cols = [*RAW_COLUMNS, "pattern", "attempt_id"]
    if not rows:
        return pd.DataFrame(columns=cols)
    raw = pd.DataFrame(rows, columns=cols)
    out = pd.DataFrame(
        {
            "ts": pd.to_datetime(raw["Timestamp"], format=_TS_FORMAT)
            .astype("datetime64[s]")
            .astype("int64"),
            "src": account_id(raw["From Bank"].to_numpy(), raw["From Account"].to_numpy()),
            "dst": account_id(raw["To Bank"].to_numpy(), raw["To Account"].to_numpy()),
            "amount_paid": raw["Amount Paid"].astype(float).round(2),
            "pattern": raw["pattern"],
            "attempt_id": raw["attempt_id"].astype(int),
        }
    )
    return out


def attach_patterns(df: pd.DataFrame, patterns: pd.DataFrame) -> pd.DataFrame:
    """Add ``pattern`` and ``attempt_id`` columns by matching (time, from, to, amount)."""
    key = ["ts", "src", "dst", "amount_paid"]
    left = df[key].astype({"src": str, "dst": str}).assign(amount_paid=df["amount_paid"].round(2))
    right = patterns.drop_duplicates(key)
    merged = left.merge(right, on=key, how="left")
    out = df.copy()
    out["pattern"] = pd.Categorical(merged["pattern"].to_numpy(), categories=PATTERNS)
    out["attempt_id"] = merged["attempt_id"].astype("Int64").to_numpy()
    return out


def write_amlworld_csv(df: pd.DataFrame, path: str | Path) -> None:
    """Write a tidy table back in the raw Kaggle layout (used by the synthetic generator)."""
    banks_src = df["src"].astype(str).str.split("_", n=1, expand=True)
    banks_dst = df["dst"].astype(str).str.split("_", n=1, expand=True)
    raw = pd.DataFrame(
        {
            "Timestamp": pd.to_datetime(df["ts"], unit="s").dt.strftime(_TS_FORMAT),
            "From Bank": banks_src[0],
            "Account": banks_src[1],
            "To Bank": banks_dst[0],
            "Account.1": banks_dst[1],
            "Amount Received": df["amount_received"].round(2),
            "Receiving Currency": df["recv_currency"].astype(str),
            "Amount Paid": df["amount_paid"].round(2),
            "Payment Currency": df["pay_currency"].astype(str),
            "Payment Format": df["payment_format"].astype(str),
            "Is Laundering": df[TARGET].astype(int),
        }
    )
    raw.columns = [c if c != "Account.1" else "Account" for c in raw.columns]
    raw.to_csv(path, index=False)
