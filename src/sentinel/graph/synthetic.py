"""Synthetic AMLworld-shaped transfers with labelled laundering typologies.

Used for tests, CI and the zero-download quickstart. Background activity comes from accounts
with a few regular counterparties (plus some hubs such as payroll or merchants); laundering
attempts follow the eight AMLworld typologies and move money through short-lived mule
accounts within hours. Numbers produced on this data say nothing about real performance.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sentinel.graph.amlworld import (
    CURRENCIES,
    PATTERNS,
    PAYMENT_FORMATS,
    RAW_COLUMNS,
    TARGET,
    USD_RATES,
    tidy_transactions,
)

START = pd.Timestamp("2022-09-01").value // 1_000_000_000
_HOME_CURRENCY = (
    ["US Dollar"] * 12 + ["Euro"] * 3 + ["UK Pound", "Yuan", "Rupee", "Canadian Dollar"]
)
_FORMAT_P = np.array([0.30, 0.01, 0.12, 0.25, 0.22, 0.03, 0.07])  # follows PAYMENT_FORMATS
_LAUNDER_FORMAT_P = np.array([0.45, 0.05, 0.15, 0.10, 0.10, 0.0, 0.15])


def make_aml_transactions(
    n_accounts: int = 2_000,
    days: int = 10,
    n_attempts: int = 60,
    n_banks: int = 30,
    seed: int = 7,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(edges, patterns)``: the tidy edge table (with ``pattern``/``attempt_id``) and
    the laundering transfers grouped by attempt, as in ``*_Patterns.txt``."""
    rng = np.random.default_rng(seed)
    horizon = days * 86_400
    banks = rng.integers(1, n_banks + 1, n_accounts)
    accounts = [f"{b}_{rng.integers(0x10000000, 0xFFFFFFFF):X}" for b in banks]
    home = rng.choice(_HOME_CURRENCY, n_accounts)
    scale = rng.lognormal(6.0, 1.3, n_accounts)  # typical amount per account, in USD
    rate = rng.lognormal(-0.3, 0.8, n_accounts)  # transfers per day
    hubs = rng.choice(n_accounts, max(5, n_accounts // 80), replace=False)

    rows: list[tuple] = []  # (t, src, dst, amount_usd, format, label, pattern, attempt)
    for a in range(n_accounts):
        k = int(rng.integers(2, 7))
        partners = np.concatenate([rng.choice(n_accounts, k), rng.choice(hubs, 2)])
        n_tx = rng.poisson(rate[a] * days)
        for t in np.sort(rng.uniform(0, horizon, n_tx)):
            if rng.random() < 0.04:
                dst, fmt = a, "Reinvestment"
            else:
                dst = (
                    int(rng.choice(partners))
                    if rng.random() < 0.9
                    else int(rng.integers(n_accounts))
                )
                fmt = rng.choice(PAYMENT_FORMATS, p=_FORMAT_P / _FORMAT_P.sum())
            amt = float(rng.lognormal(np.log(scale[a]), 0.6))
            rows.append((t, a, dst, amt, fmt, 0, None, None))

    next_id = n_accounts
    extra: list[int] = []

    def mules(n: int) -> list[int]:
        nonlocal next_id
        # Mostly fresh accounts, sometimes an existing quiet account is recruited.
        out = []
        for _ in range(n):
            if rng.random() < 0.3:
                out.append(int(rng.integers(n_accounts)))
            else:
                out.append(next_id)
                extra.append(next_id)
                next_id += 1
        return out

    for attempt in range(n_attempts):
        pattern = PATTERNS[attempt % len(PATTERNS)]
        t0 = float(rng.uniform(0.05 * horizon, 0.95 * horizon))
        amount = float(rng.lognormal(9.0, 0.7))
        for t, s, d, amt in _typology(rng, pattern, t0, amount, mules):
            if t < horizon:
                fmt = rng.choice(PAYMENT_FORMATS, p=_LAUNDER_FORMAT_P / _LAUNDER_FORMAT_P.sum())
                rows.append((t, s, d, amt, fmt, 1, pattern, attempt))

    n_total = next_id
    extra_banks = rng.integers(1, n_banks + 1, len(extra))
    for b in extra_banks:
        accounts.append(f"{b}_{rng.integers(0x10000000, 0xFFFFFFFF):X}")
    home = np.concatenate([home, rng.choice(_HOME_CURRENCY, n_total - n_accounts)])

    rows.sort(key=lambda r: r[0])
    t, s, d, amt_usd, fmt, y, pat, att = map(list, zip(*rows, strict=True))
    s, d = np.array(s), np.array(d)
    cur_pay = home[s]
    cross = rng.random(len(rows)) < 0.03
    cur_recv = np.where(cross, rng.choice(CURRENCIES[:6], len(rows)), cur_pay)
    usd = np.array(amt_usd)
    paid = usd / np.array([USD_RATES[c] for c in cur_pay])
    received = usd / np.array([USD_RATES[c] for c in cur_recv])
    stamps = pd.to_datetime(START + np.floor(np.array(t) / 60).astype(np.int64) * 60, unit="s")
    banks_all = [a.split("_")[0] for a in accounts]
    ids_all = [a.split("_")[1] for a in accounts]
    raw = pd.DataFrame(
        {
            RAW_COLUMNS[0]: stamps.strftime("%Y/%m/%d %H:%M"),
            RAW_COLUMNS[1]: [banks_all[i] for i in s],
            RAW_COLUMNS[2]: [ids_all[i] for i in s],
            RAW_COLUMNS[3]: [banks_all[i] for i in d],
            RAW_COLUMNS[4]: [ids_all[i] for i in d],
            RAW_COLUMNS[5]: received.round(2),
            RAW_COLUMNS[6]: cur_recv,
            RAW_COLUMNS[7]: paid.round(2),
            RAW_COLUMNS[8]: cur_pay,
            RAW_COLUMNS[9]: fmt,
            RAW_COLUMNS[10]: y,
        }
    )
    edges = tidy_transactions(raw)  # stable sort on already-sorted minutes keeps row order
    edges["pattern"] = pd.Categorical(pat, categories=PATTERNS)
    edges["attempt_id"] = pd.array(att, dtype="Int64")
    patterns = edges.loc[edges[TARGET] == 1].sort_values(["attempt_id", "edge_id"])
    return edges, patterns.reset_index(drop=True)


def _typology(rng, pattern: str, t0: float, amount: float, mules):
    """Yield ``(time, src, dst, amount_usd)`` for one laundering attempt."""

    def step(t: float) -> float:
        return t + float(rng.uniform(600, 4 * 3_600))

    def fee(a: float) -> float:
        return a * float(rng.uniform(0.95, 0.995))

    k = int(rng.integers(4, 13))
    t = t0
    if pattern == "FAN-OUT":
        hub, *dsts = mules(k + 1)
        for d in dsts:
            t = step(t) if rng.random() < 0.5 else t
            yield t, hub, d, fee(amount / k)
    elif pattern == "FAN-IN":
        hub, *srcs = mules(k + 1)
        for s in srcs:
            t = step(t) if rng.random() < 0.5 else t
            yield t, s, hub, fee(amount / k)
    elif pattern == "CYCLE":
        ring = mules(int(rng.integers(3, 8)))
        a = amount
        for i, s in enumerate(ring):
            t, a = step(t), fee(a)
            yield t, s, ring[(i + 1) % len(ring)], a
    elif pattern == "SCATTER-GATHER":
        src, sink, *mid = mules(k + 2)
        times = []
        for m in mid:
            t1 = step(t0)
            times.append(t1)
            yield t1, src, m, fee(amount / k)
        for m in mid:
            yield step(max(times)), m, sink, fee(amount / k)
    elif pattern == "GATHER-SCATTER":
        hub, *rest = mules(2 * k + 1)
        srcs, dsts = rest[:k], rest[k:]
        tin = [step(t0) for _ in srcs]
        for s, t1 in zip(srcs, tin, strict=True):
            yield t1, s, hub, fee(amount / k)
        for d in dsts:
            yield step(max(tin)), hub, d, fee(amount / k)
    elif pattern == "STACK":
        n = max(2, k // 3)
        layers = [mules(n) for _ in range(3)]
        for li in range(2):
            t = step(t)
            for s in layers[li]:
                for d in layers[li + 1]:
                    yield t + float(rng.uniform(0, 1_800)), s, d, fee(amount / n / n)
    elif pattern == "BIPARTITE":
        n = max(2, k // 2)
        left, right = mules(n), mules(n)
        for s in left:
            for d in rng.choice(right, int(rng.integers(1, n + 1)), replace=False):
                yield step(t0), s, int(d), fee(amount / n)
    else:  # RANDOM: money hops through a random chain of accounts
        chain = mules(int(rng.integers(3, 8)))
        a = amount
        for s, d in zip(chain[:-1], chain[1:], strict=True):
            t, a = step(t), fee(a)
            yield t, s, d, a


def write_patterns_txt(patterns: pd.DataFrame, path: str | Path) -> None:
    """Write laundering transfers in the ``*_Patterns.txt`` layout."""
    lines: list[str] = []
    for _, grp in patterns.groupby("attempt_id", sort=True):
        name = str(grp["pattern"].iloc[0])
        lines.append(f"BEGIN LAUNDERING ATTEMPT - {name}")
        for r in grp.itertuples(index=False):
            sb, sa = str(r.src).split("_", 1)
            db, da = str(r.dst).split("_", 1)
            stamp = pd.to_datetime(r.ts, unit="s").strftime("%Y/%m/%d %H:%M")
            lines.append(
                f"{stamp},{sb},{sa},{db},{da},{r.amount_received:.2f},{r.recv_currency},"
                f"{r.amount_paid:.2f},{r.pay_currency},{r.payment_format},1"
            )
        lines.append(f"END LAUNDERING ATTEMPT - {name}")
        lines.append("")
    Path(path).write_text("\n".join(lines), encoding="utf-8")
