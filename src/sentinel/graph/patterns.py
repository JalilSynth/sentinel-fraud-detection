"""Explainable laundering motifs around an account.

Models say *how risky* a transfer is; investigators need to know *why*. Given the transfers
around a suspicious account, these miners name the AMLworld typology that fits and return the
exact transfers that form it, so an analyst (or the phase 3 investigator agent) can cite them.

* fan-out / fan-in: one account sends to / receives from many distinct accounts in a window
* cycle: money returns to where it started, with increasing timestamps
* scatter-gather: A splits money over several intermediaries that all forward it to B
* gather-scatter: many senders into one hub that then pays out to many receivers

Everything runs on a small ego subgraph (networkx), never on the full graph.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import networkx as nx
import numpy as np
import pandas as pd

DAY = 86_400


@dataclass
class Finding:
    pattern: str
    accounts: list[str]
    edge_ids: list[int]
    total_usd: float
    start_ts: int
    end_ts: int
    detail: str = ""
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def ego_edges(
    edges: pd.DataFrame,
    account: str,
    hops: int = 2,
    window: tuple[int, int] | None = None,
    max_edges: int = 5_000,
) -> pd.DataFrame:
    """Transfers within ``hops`` of ``account`` (both directions), optionally in a time window.

    High-degree hubs are not expanded beyond the first hop to keep the subgraph small.
    """
    e = edges
    if window is not None:
        e = e[(e["ts"] >= window[0]) & (e["ts"] <= window[1])]
    src, dst = e["src"].astype(str), e["dst"].astype(str)
    frontier, seen = {account}, {account}
    keep = np.zeros(len(e), dtype=bool)
    for hop in range(hops):
        mask = src.isin(frontier).to_numpy() | dst.isin(frontier).to_numpy()
        keep |= mask
        nxt = set(src[mask]) | set(dst[mask])
        nxt -= seen
        if hop == 0:
            deg = pd.concat([src[mask], dst[mask]]).value_counts()
            nxt = {a for a in nxt if deg.get(a, 0) < 200}
        seen |= nxt
        frontier = nxt
        if keep.sum() > max_edges:
            break
    sub = e[keep]
    if len(sub) > max_edges:
        sub = sub.sort_values("ts").tail(max_edges)
    return sub


def _finding(pattern, sub: pd.DataFrame, accounts, detail="", **extra) -> Finding:
    return Finding(
        pattern=pattern,
        accounts=list(dict.fromkeys(str(a) for a in accounts)),
        edge_ids=[int(x) for x in sub["edge_id"]],
        total_usd=round(float(sub["amount_usd"].sum()), 2),
        start_ts=int(sub["ts"].min()),
        end_ts=int(sub["ts"].max()),
        detail=detail,
        extra=extra,
    )


def find_fans(
    sub: pd.DataFrame, account: str, min_degree: int = 5, window_secs: int = 2 * DAY
) -> list[Finding]:
    out = []
    for pattern, me, other in (("FAN-OUT", "src", "dst"), ("FAN-IN", "dst", "src")):
        mine = sub[(sub[me].astype(str) == account) & (sub[other].astype(str) != account)]
        if mine.empty:
            continue
        mine = mine.sort_values("ts")
        ts = mine["ts"].to_numpy()
        cps = mine[other].astype(str).to_numpy()
        best, best_lo, best_hi = 0, 0, 0
        lo = 0
        for hi in range(len(mine)):
            while ts[hi] - ts[lo] > window_secs:
                lo += 1
            n = len(set(cps[lo : hi + 1]))
            if n > best:
                best, best_lo, best_hi = n, lo, hi
        if best >= min_degree:
            part = mine.iloc[best_lo : best_hi + 1]
            out.append(
                _finding(
                    pattern,
                    part,
                    [account, *part[other].astype(str)],
                    f"{best} distinct counterparties within {window_secs / 3600:.0f}h",
                    degree=best,
                )
            )
    return out


def _graph(sub: pd.DataFrame) -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    for r in sub[["edge_id", "src", "dst", "ts", "amount_usd"]].itertuples(index=False):
        g.add_edge(
            str(r.src), str(r.dst), key=int(r.edge_id), ts=int(r.ts), amt=float(r.amount_usd)
        )
    return g


def find_cycles(
    sub: pd.DataFrame, account: str, max_len: int = 8, window_secs: int = 7 * DAY, limit: int = 5
) -> list[Finding]:
    """Time-respecting cycles through ``account``: each hop happens after the previous one."""
    g = _graph(sub[sub["src"].astype(str) != sub["dst"].astype(str)])
    if account not in g:
        return []
    out: list[Finding] = []
    simple = nx.DiGraph(g)

    def edges_between(a, b, after):
        cands = [(k, d) for k, d in g.get_edge_data(a, b).items() if d["ts"] >= after]
        return min(cands, key=lambda kd: kd[1]["ts"]) if cands else None

    for cyc in nx.simple_cycles(simple, length_bound=max_len):
        if account not in cyc or len(cyc) < 2:
            continue
        i = cyc.index(account)
        cyc = cyc[i:] + cyc[:i]
        t, chain = -np.inf, []
        for a, b in zip(cyc, cyc[1:] + cyc[:1], strict=True):
            e = edges_between(a, b, t)
            if e is None:
                break
            chain.append(e[0])
            t = e[1]["ts"]
        else:
            part = sub[sub["edge_id"].isin(chain)]
            if part["ts"].max() - part["ts"].min() <= window_secs:
                out.append(_finding("CYCLE", part, cyc, f"{len(cyc)}-hop cycle back to {account}"))
        if len(out) >= limit:
            break
    return out


def find_scatter_gather(
    sub: pd.DataFrame, account: str, min_paths: int = 3, window_secs: int = 3 * DAY
) -> list[Finding]:
    """``account`` as the source or sink of several two-hop paths through distinct mules."""
    e = sub.assign(src=sub["src"].astype(str), dst=sub["dst"].astype(str))
    out = []
    for role in ("source", "sink"):
        if role == "source":  # account -> mid -> end
            hop1 = e[e["src"] == account].rename(columns={"dst": "mid"})
            hop2 = e[(e["dst"] != account)].rename(columns={"src": "mid", "dst": "end"})
        else:  # end -> mid -> account
            hop1 = e[e["dst"] == account].rename(columns={"src": "mid"})
            hop2 = e[(e["src"] != account)].rename(columns={"dst": "mid", "src": "end"})
        if hop1.empty:
            continue
        m = hop1[["mid", "ts", "edge_id"]].merge(
            hop2[["mid", "end", "ts", "edge_id"]], on="mid", suffixes=("_1", "_2")
        )
        m = m[(m["mid"] != account) & (m["end"] != account) & (m["end"] != m["mid"])]
        ordered = (m["ts_2"] >= m["ts_1"]) if role == "source" else (m["ts_1"] >= m["ts_2"])
        m = m[ordered & ((m["ts_1"] - m["ts_2"]).abs() <= window_secs)]
        for end, grp in m.groupby("end"):
            mids = list(grp["mid"].unique())
            if len(mids) >= min_paths:
                ids = set(grp["edge_id_1"]) | set(grp["edge_id_2"])
                part = sub[sub["edge_id"].isin(ids)]
                accts = [account, *mids, end] if role == "source" else [end, *mids, account]
                out.append(
                    _finding(
                        "SCATTER-GATHER",
                        part,
                        accts,
                        f"{len(mids)} intermediaries between {accts[0]} and {accts[-1]}",
                        intermediaries=len(mids),
                    )
                )
    return out


def find_gather_scatter(
    sub: pd.DataFrame, account: str, min_degree: int = 3, window_secs: int = 3 * DAY
) -> list[Finding]:
    s, d = sub["src"].astype(str), sub["dst"].astype(str)
    inc = sub[(d == account) & (s != account)]
    outg = sub[(s == account) & (d != account)]
    if inc.empty or outg.empty:
        return []
    t_in = inc["ts"].max()
    outg = outg[(outg["ts"] >= inc["ts"].min()) & (outg["ts"] - t_in <= window_secs)]
    n_in, n_out = inc["src"].astype(str).nunique(), outg["dst"].astype(str).nunique()
    if n_in >= min_degree and n_out >= min_degree:
        part = pd.concat([inc, outg])
        return [
            _finding(
                "GATHER-SCATTER",
                part,
                [*inc["src"].astype(str), account, *outg["dst"].astype(str)],
                f"{n_in} senders into {account}, then {n_out} receivers",
                senders=n_in,
                receivers=n_out,
            )
        ]
    return []


def explain_account(
    edges: pd.DataFrame,
    account: str,
    around_ts: int | None = None,
    hops: int = 4,
    days: float = 7.0,
) -> dict:
    """Ego subgraph plus every motif found through ``account``.

    Returns ``{"account", "subgraph" (DataFrame), "findings" (list of dict)}``.
    """
    window = None
    if around_ts is not None:
        half = int(days * DAY / 2)
        window = (around_ts - half, around_ts + half)
    sub = ego_edges(edges, account, hops=hops, window=window)
    findings: list[Finding] = []
    findings += find_fans(sub, account)
    findings += find_cycles(sub, account)
    findings += find_scatter_gather(sub, account)
    findings += find_gather_scatter(sub, account)
    findings.sort(key=lambda f: -len(f.edge_ids))
    return {"account": account, "subgraph": sub, "findings": [f.to_dict() for f in findings]}
