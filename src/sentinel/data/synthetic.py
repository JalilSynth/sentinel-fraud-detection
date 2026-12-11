"""Synthetic transactions with the IEEE-CIS column layout.

Used for tests, CI and the zero-download quickstart. Fraud is injected through patterns a real
model should pick up (bursts of activity on one card, unusual amounts, risky email domains,
mismatched devices), so the full pipeline can be exercised end to end. Numbers produced on
this data say nothing about real-world performance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sentinel.data.ieee_cis import downcast

_EMAILS = ["gmail.com", "yahoo.com", "hotmail.com", "anonymous.com", "outlook.com", "icloud.com"]
_RISKY_EMAILS = ["protonmail.com", "mail.com"]
_PRODUCTS = ["W", "C", "R", "H", "S"]
_DEVICES = ["desktop", "mobile"]


def make_transactions(
    n_cards: int = 800,
    days: int = 60,
    fraud_card_rate: float = 0.04,
    seed: int = 7,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    horizon = days * 86_400
    for card in range(n_cards):
        card1 = 1000 + card
        addr1 = float(rng.integers(100, 540))
        card_open_day = int(rng.integers(0, 400))
        email = rng.choice(_EMAILS)
        device = rng.choice(_DEVICES, p=[0.6, 0.4])
        base_amt = float(rng.lognormal(3.6, 0.8))
        n_tx = int(rng.poisson(12)) + 1
        times = np.sort(rng.uniform(0, horizon, n_tx))
        is_bad = rng.random() < fraud_card_rate
        attack_start = float(rng.uniform(0.3 * horizon, 0.95 * horizon)) if is_bad else np.inf

        for t in times:
            if t >= attack_start:
                continue
            rows.append(
                _row(rng, card1, addr1, card_open_day, t, base_amt, email, device, fraud=False)
            )

        if rng.random() < 0.08:
            # Legit shopping spree: a burst that looks like an attack but is not.
            spree_start = float(rng.uniform(0, horizon))
            spree = spree_start + np.sort(rng.uniform(0, 7_200, int(rng.integers(3, 8))))
            for t in spree[(spree < horizon) & (spree < attack_start)]:
                rows.append(
                    _row(
                        rng,
                        card1,
                        addr1,
                        card_open_day,
                        t,
                        base_amt * float(rng.uniform(1, 3)),
                        email,
                        device,
                        fraud=False,
                    )
                )

        if is_bad:
            # Account takeover: a burst of 4-10 transactions within ~2 hours.
            burst = attack_start + np.sort(rng.uniform(0, 7_200, int(rng.integers(4, 11))))
            risky_email = rng.choice(_RISKY_EMAILS + _EMAILS[:2])
            for t in burst[burst < horizon]:
                rows.append(
                    _row(
                        rng,
                        card1,
                        addr1,
                        card_open_day,
                        t,
                        base_amt * float(rng.uniform(2.0, 6.0)),
                        risky_email,
                        rng.choice(_DEVICES, p=[0.3, 0.7]),
                        fraud=True,
                    )
                )

    df = pd.DataFrame(rows).sort_values("TransactionDT", kind="stable").reset_index(drop=True)
    df.insert(0, "TransactionID", np.arange(2_987_000, 2_987_000 + len(df)))
    return downcast(df)


def _row(rng, card1, addr1, open_day, t, amt, email, device, fraud: bool) -> dict:
    day = int(t // 86_400)
    amount = round(float(max(0.5, rng.normal(amt, amt * 0.25))), 2)
    return {
        "isFraud": int(fraud),
        "TransactionDT": int(86_400 + t),  # IEEE-CIS starts at 86,400 seconds
        "TransactionAmt": amount,
        "ProductCD": rng.choice(_PRODUCTS, p=[0.7, 0.12, 0.08, 0.06, 0.04]),
        "card1": card1,
        "card2": float(rng.integers(100, 600)),
        "card4": rng.choice(["visa", "mastercard", "discover", "american express"]),
        "card6": rng.choice(["debit", "credit"], p=[0.75, 0.25]),
        "addr1": addr1,
        "dist1": float(rng.exponential(30 if not fraud else 70)),
        "P_emaildomain": email,
        "C1": float(rng.poisson(1.8 if fraud else 1.2)),
        "C13": float(rng.poisson(12 if fraud else 15)),
        "D1": float(day + open_day),  # days since card opened -> day - D1 is constant per card
        "D15": float(rng.integers(0, 400)),
        "M4": rng.choice(["M0", "M1", "M2"]),
        "V258": float(rng.normal(1.15 if fraud else 1.0, 0.3)),
        "DeviceType": device,
    }
