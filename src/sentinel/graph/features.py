"""Leak-free graph features for every transfer, identical offline (batch) and online (stream).

A transfer ``s -> d`` at stream position ``i`` only sees transfers at positions ``< i``
(the table is sorted by time, ties keep file order, exactly the order a stream replays them):

* ``src_out_*``  what ``s`` sent before: counts and USD sums in 1h/24h/7d windows, lifetime
  count, seconds since its previous transfer, amount versus its mean, distinct receivers
* ``src_in_*``   what ``s`` received before (money arriving and leaving fast = pass-through)
* ``dst_in_*``   what ``d`` received before, distinct senders (fan-in)
* ``dst_out_*``  what ``d`` sent before
* ``pair_n_prev`` / ``reverse_n_prev``  earlier ``s -> d`` and ``d -> s`` transfers (2-cycles)
* ``src_passthrough_24h``  received in 24h / (sent in 24h + this amount)

plus row-level edge features (log amount, currency, format, same bank, hour, ...).

The batch version is vectorised with sorted composite keys and ``searchsorted`` so it runs on
the 5M transfers of HI-Small in seconds; :class:`GraphFeatureStore` keeps per-account state
for streaming, and :mod:`sentinel.stream.redis_store` holds the same state in Redis.
``tests/test_graph_features.py`` checks that all three agree.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from sentinel.graph.amlworld import CURRENCIES, PAYMENT_FORMATS, USD_RATES

WINDOWS: dict[str, int] = {"1h": 3_600, "24h": 86_400, "7d": 7 * 86_400}
MAX_WINDOW = max(WINDOWS.values())

EDGE_NUMERIC = [
    "log_amount_usd",
    "amount_ratio",
    "cross_currency",
    "same_bank",
    "self_loop",
    "hour",
    "weekday",
    "round_amount",
]
EDGE_CATEGORICAL = ["payment_format", "pay_currency"]


def _stream_names(prefix: str, with_amount: bool, extra: tuple[str, ...] = ()) -> list[str]:
    names = []
    for w in WINDOWS:
        names.append(f"{prefix}_cnt_{w}")
        if with_amount:
            names.append(f"{prefix}_amt_{w}")
    names.append(f"{prefix}_n_prev")
    return names + [f"{prefix}_{e}" for e in extra]


GRAPH_FEATURES: list[str] = [
    *_stream_names("src_out", True, ("secs_since_prev", "amt_to_mean", "distinct")),
    *_stream_names("src_in", True),
    *_stream_names("dst_in", True, ("distinct",)),
    *_stream_names("dst_out", False),
    "pair_n_prev",
    "reverse_n_prev",
    "src_passthrough_24h",
]
EDGE_FEATURES: list[str] = EDGE_NUMERIC + EDGE_CATEGORICAL
ALL_FEATURES: list[str] = EDGE_FEATURES + GRAPH_FEATURES


# --------------------------------------------------------------------------- row features
def edge_features(df: pd.DataFrame) -> pd.DataFrame:
    """Row-level features; works on the tidy table or on a one-row frame from the stream."""
    usd = df["amount_usd"].astype(float)
    recv_rate = df["recv_currency"].astype(str).map(USD_RATES).fillna(1.0).astype(float)
    recv_usd = df["amount_received"].astype(float) * recv_rate
    ts = pd.to_datetime(df["ts"].astype("int64"), unit="s")
    out = pd.DataFrame(index=df.index)
    out["log_amount_usd"] = np.log1p(usd).astype(np.float32)
    out["amount_ratio"] = (recv_usd / usd.where(usd > 0)).astype(np.float32)
    out["cross_currency"] = (
        df["pay_currency"].astype(str) != df["recv_currency"].astype(str)
    ).astype(np.float32)
    out["same_bank"] = (
        df["src_bank"].astype("Int64").to_numpy() == df["dst_bank"].astype("Int64").to_numpy()
    ).astype(np.float32)
    out["self_loop"] = (df["src"].astype(str) == df["dst"].astype(str)).astype(np.float32)
    out["hour"] = ts.dt.hour.astype(np.float32)
    out["weekday"] = ts.dt.weekday.astype(np.float32)
    paid = df["amount_paid"].astype(float)
    out["round_amount"] = (np.isclose(paid % 100, 0) & (paid >= 100)).astype(np.float32)
    out["payment_format"] = pd.Categorical(
        df["payment_format"].astype(str), categories=PAYMENT_FORMATS
    )
    out["pay_currency"] = pd.Categorical(df["pay_currency"].astype(str), categories=CURRENCIES)
    return out


# --------------------------------------------------------------------------- batch features
def _past_stats(
    ev_ent: np.ndarray,
    ev_pos: np.ndarray,
    ev_time: np.ndarray,
    ev_val: np.ndarray,
    q_ent: np.ndarray,
    q_pos: np.ndarray,
    q_time: np.ndarray,
    windows: dict[str, int] | None,
) -> dict[str, np.ndarray]:
    """For each query, stats over events of the same entity with position < query position.

    Events must be in stream order (time non-decreasing with position). Returns ``n``
    (count), ``sum`` (of ``ev_val``), ``last_t`` and, per window, ``cnt_w`` / ``sum_w`` over
    events with time >= query time - w.
    """
    order = np.lexsort((ev_pos, ev_ent))
    e, p, tt, v = ev_ent[order], ev_pos[order], ev_time[order], ev_val[order]
    tmin = int(min(tt.min(initial=0), q_time.min(initial=0)))
    shift = MAX_WINDOW + 1
    big_p = int(max(p.max(initial=0), q_pos.max(initial=0))) + 2
    big_t = int(max(tt.max(initial=0), q_time.max(initial=0))) - tmin + 2 * shift
    e64, q64 = e.astype(np.int64), q_ent.astype(np.int64)
    comp_p = e64 * big_p + p
    comp_t = e64 * big_t + (tt - tmin + shift)
    csum = np.concatenate([[0.0], np.cumsum(v, dtype=np.float64)])

    start = np.searchsorted(comp_p, q64 * big_p, side="left")
    hi = np.searchsorted(comp_p, q64 * big_p + q_pos, side="left")
    n = hi - start
    out: dict[str, np.ndarray] = {
        "n": n.astype(np.float64),
        "sum": csum[hi] - csum[start],
        "last_t": np.where(n > 0, tt[np.maximum(hi - 1, 0)], np.nan),
    }
    for name, w in (windows or {}).items():
        lo = np.searchsorted(comp_t, q64 * big_t + (q_time - w - tmin + shift), side="left")
        lo = np.clip(lo, start, hi)
        out[f"cnt_{name}"] = (hi - lo).astype(np.float64)
        out[f"sum_{name}"] = csum[hi] - csum[lo]
    return out


def graph_features(edges: pd.DataFrame) -> pd.DataFrame:
    """Past-only graph features for every row of a tidy edge table (sorted by time)."""
    if not edges["ts"].is_monotonic_increasing:
        raise ValueError("edges must be sorted by ts (stream order)")
    n = len(edges)
    src_s, dst_s = edges["src"].astype(str).to_numpy(), edges["dst"].astype(str).to_numpy()
    codes, uniques = pd.factorize(np.concatenate([src_s, dst_s]))
    src, dst = codes[:n].astype(np.int64), codes[n:].astype(np.int64)
    pos = np.arange(n, dtype=np.int64)
    t = edges["ts"].to_numpy(dtype=np.int64)
    amt = edges["amount_usd"].to_numpy(dtype=np.float64)
    n_nodes = len(uniques)

    pair_key = src * n_nodes + dst
    pair_codes, pair_uniques = pd.factorize(pair_key)
    rev = pd.Index(pair_uniques).get_indexer(dst * n_nodes + src)
    rev = np.where(rev < 0, len(pair_uniques), rev)
    first_pair = (~pd.Series(pair_codes).duplicated()).to_numpy(dtype=np.float64)

    out: dict[str, np.ndarray] = {}

    def add(prefix, ev_ent, q_ent, with_amount, extra=()):
        st = _past_stats(ev_ent, pos, t, amt, q_ent, pos, t, WINDOWS)
        for w in WINDOWS:
            out[f"{prefix}_cnt_{w}"] = st[f"cnt_{w}"]
            if with_amount:
                out[f"{prefix}_amt_{w}"] = st[f"sum_{w}"]
        out[f"{prefix}_n_prev"] = st["n"]
        if "secs_since_prev" in extra:
            out[f"{prefix}_secs_since_prev"] = t - st["last_t"]
            with np.errstate(divide="ignore", invalid="ignore"):
                out[f"{prefix}_amt_to_mean"] = np.where(
                    st["n"] > 0, amt / (st["sum"] / np.maximum(st["n"], 1)), np.nan
                )
        if "distinct" in extra:
            out[f"{prefix}_distinct"] = _past_stats(
                ev_ent, pos, t, first_pair, q_ent, pos, t, None
            )["sum"]

    add("src_out", src, src, True, ("secs_since_prev", "distinct"))
    add("src_in", dst, src, True)
    add("dst_in", dst, dst, True, ("distinct",))
    add("dst_out", src, dst, False)
    ones = np.ones(n)
    out["pair_n_prev"] = _past_stats(pair_codes, pos, t, ones, pair_codes, pos, t, None)["n"]
    out["reverse_n_prev"] = _past_stats(pair_codes, pos, t, ones, rev, pos, t, None)["n"]
    out["src_passthrough_24h"] = out["src_in_amt_24h"] / (out["src_out_amt_24h"] + amt)

    frame = pd.DataFrame({k: out[k].astype(np.float32) for k in GRAPH_FEATURES}, index=edges.index)
    return frame


def build_features(edges: pd.DataFrame) -> pd.DataFrame:
    """Edge plus graph features, columns in ``ALL_FEATURES`` order."""
    return pd.concat([edge_features(edges), graph_features(edges)], axis=1)[ALL_FEATURES]


# --------------------------------------------------------------------------- streaming store
@dataclass
class _Account:
    out_ev: deque = field(default_factory=deque)  # (t, amount_usd) within MAX_WINDOW
    in_ev: deque = field(default_factory=deque)
    out_n: int = 0
    in_n: int = 0
    out_total: float = 0.0
    out_last_t: int | None = None
    out_partners: set = field(default_factory=set)
    in_partners: set = field(default_factory=set)


class GraphFeatureStore:
    """In-memory streaming state with the same semantics as :func:`graph_features`.

    Call :meth:`features` before :meth:`update` for each transfer (or
    :meth:`score_and_update`). A transaction is a dict with at least ``ts``, ``src``, ``dst``
    and ``amount_usd``.
    """

    def __init__(self):
        self._acc: dict[str, _Account] = {}
        self._pairs: dict[tuple[str, str], int] = {}

    def _get(self, a: str) -> _Account:
        return self._acc.get(a) or _Account()

    @staticmethod
    def _window(events: deque, t: int) -> dict[str, tuple[int, float]]:
        res = {}
        for name, w in WINDOWS.items():
            vals = [x[1] for x in events if x[0] >= t - w]
            res[name] = (len(vals), float(sum(vals)))
        return res

    def features(self, tx: dict) -> dict[str, float]:
        t, amt = int(tx["ts"]), float(tx["amount_usd"])
        s, d = str(tx["src"]), str(tx["dst"])
        sa, da = self._get(s), self._get(d)
        f: dict[str, float] = {}
        for prefix, events, n_prev, with_amount in (
            ("src_out", sa.out_ev, sa.out_n, True),
            ("src_in", sa.in_ev, sa.in_n, True),
            ("dst_in", da.in_ev, da.in_n, True),
            ("dst_out", da.out_ev, da.out_n, False),
        ):
            for w, (cnt, total) in self._window(events, t).items():
                f[f"{prefix}_cnt_{w}"] = float(cnt)
                if with_amount:
                    f[f"{prefix}_amt_{w}"] = total
            f[f"{prefix}_n_prev"] = float(n_prev)
        f["src_out_secs_since_prev"] = float(t - sa.out_last_t) if sa.out_n else np.nan
        f["src_out_amt_to_mean"] = amt / (sa.out_total / sa.out_n) if sa.out_n else np.nan
        f["src_out_distinct"] = float(len(sa.out_partners))
        f["dst_in_distinct"] = float(len(da.in_partners))
        f["pair_n_prev"] = float(self._pairs.get((s, d), 0))
        f["reverse_n_prev"] = float(self._pairs.get((d, s), 0))
        f["src_passthrough_24h"] = f["src_in_amt_24h"] / (f["src_out_amt_24h"] + amt)
        return {k: f[k] for k in GRAPH_FEATURES}

    def update(self, tx: dict) -> None:
        t, amt = int(tx["ts"]), float(tx["amount_usd"])
        s, d = str(tx["src"]), str(tx["dst"])
        sa = self._acc.setdefault(s, _Account())
        da = self._acc.setdefault(d, _Account())
        sa.out_ev.append((t, amt))
        sa.out_n += 1
        sa.out_total += amt
        sa.out_last_t = t
        sa.out_partners.add(d)
        da.in_ev.append((t, amt))
        da.in_n += 1
        da.in_partners.add(s)
        self._pairs[(s, d)] = self._pairs.get((s, d), 0) + 1
        for ev in (sa.out_ev, da.in_ev):
            while ev and ev[0][0] < t - MAX_WINDOW:
                ev.popleft()

    def score_and_update(self, tx: dict) -> dict[str, float]:
        f = self.features(tx)
        self.update(tx)
        return f

    def __len__(self) -> int:
        return len(self._acc)


def to_transaction(row: dict) -> dict:
    """Wire format of a transfer (what the stream carries); labels are not part of it."""
    keys = (
        "edge_id",
        "ts",
        "src",
        "dst",
        "src_bank",
        "dst_bank",
        "amount_paid",
        "pay_currency",
        "amount_received",
        "recv_currency",
        "payment_format",
        "amount_usd",
    )
    out = {}
    for k in keys:
        v = row[k]
        if isinstance(v, np.generic):
            v = v.item()
        out[k] = None if v is pd.NA else (str(v) if k in ("src", "dst") else v)
    return out


def iter_transactions(edges: pd.DataFrame):
    """Yield wire-format transfers in stream order."""
    for row in edges.to_dict("records"):
        yield to_transaction(row)
