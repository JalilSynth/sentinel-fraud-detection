"""Investigation tools shared by the LangGraph agents and the MCP server.

:class:`Workspace` loads the transfers, computes the leak-free graph features once (batch, the
same code as training) and scores every transfer with the phase 2 LightGBM model. Labels are
kept apart: no tool ever returns ``is_laundering`` or the typology of the case under review.

Two rules keep the agents honest:

* **Point in time.** Each tool call takes ``as_of``: the investigator only sees transfers up to
  the alert time plus an investigation horizon (default 24h, ``0`` for strict real time).
* **Only the past is labelled.** :meth:`Toolkit.similar_cases` searches confirmed cases that
  were closed at least ``label_delay`` before the alert, like a bank's case history.

Graph questions run on pandas/networkx by default; pass a :class:`~sentinel.graph.neo4j_store.
GraphQueries` to answer neighbourhood and money-path questions from Neo4j instead.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import lightgbm as lgb
import networkx as nx
import numpy as np
import pandas as pd

from sentinel.graph.amlworld import TARGET
from sentinel.graph.features import ALL_FEATURES, GRAPH_FEATURES, build_features
from sentinel.graph.patterns import DAY, explain_account
from sentinel.models.lgbm import reason_codes

HIDDEN = (TARGET, "pattern", "attempt_id")


@dataclass
class GrayZone:
    """Scores the model is unsure about. Below ``low``: auto-close; at or above ``high``: the
    case skips triage and goes straight to investigation."""

    low: float
    high: float

    @classmethod
    def around(cls, threshold: float) -> GrayZone:
        return cls(low=threshold / 2, high=max(0.5, 2 * threshold))

    def band(self, score: float) -> str:
        if score < self.low:
            return "below"
        return "above" if score >= self.high else "gray"


def _jsonable(v):
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v


def _records(df: pd.DataFrame, cols: list[str]) -> list[dict]:
    return [{k: _jsonable(v) for k, v in r.items()} for r in df[cols].to_dict("records")]


class Workspace:
    """Transfers + features + model scores, loaded once."""

    def __init__(self, edges: pd.DataFrame, artifacts: str | Path):
        art = Path(artifacts)
        meta = json.loads((art / "metrics.json").read_text())
        self.threshold = float(meta["threshold"])
        self.feature_names = meta.get("feature_names", ALL_FEATURES)
        self.booster = lgb.Booster(model_file=str(art / "model.txt"))
        edges = edges.sort_values("ts", kind="stable").reset_index(drop=True)
        self.labels = (
            edges.set_index("edge_id")[TARGET].astype(int) if TARGET in edges else pd.Series()
        )
        self.patterns = (
            edges.set_index("edge_id")["pattern"].astype(object).fillna("NONE").astype(str)
            if "pattern" in edges
            else pd.Series(dtype=str)
        )
        self.edges = edges.drop(columns=[c for c in HIDDEN if c in edges.columns])
        self.edges["src"] = self.edges["src"].astype(str)
        self.edges["dst"] = self.edges["dst"].astype(str)
        self.X = build_features(edges)[self.feature_names]
        self.X.index = edges["edge_id"].to_numpy()
        self.scores = pd.Series(self.booster.predict(self.X), index=self.X.index, name="score")
        self.by_id = self.edges.set_index("edge_id", drop=False)

    @classmethod
    def from_csv(
        cls, data: str | Path, artifacts: str | Path, nrows: int | None = None
    ) -> Workspace:
        from sentinel.graph.amlworld import load_amlworld

        data = Path(data)
        pat = data.with_name(data.name.replace("_Trans.csv", "_Patterns.txt"))
        return cls(load_amlworld(data, pat if pat.exists() else None, nrows=nrows), artifacts)

    def gray_zone(self, low: float | None = None, high: float | None = None) -> GrayZone:
        z = GrayZone.around(self.threshold)
        return GrayZone(low if low is not None else z.low, high if high is not None else z.high)

    def alerts(self, zone: GrayZone, band: str = "gray", limit: int = 50) -> list[dict]:
        s = self.scores
        mask = (
            (s >= zone.low) & (s < zone.high)
            if band == "gray"
            else (s >= zone.high)
            if band == "above"
            else s >= zone.low
        )
        ids = s[mask].sort_values(ascending=False).index[:limit]
        return [self.case(int(i)) for i in ids]

    def case(self, edge_id: int) -> dict:
        """The alert as the triage agent sees it: transfer, score and reason codes."""
        if edge_id not in self.by_id.index:
            raise KeyError(f"unknown edge_id {edge_id}")
        row = self.by_id.loc[edge_id]
        X = self.X.loc[[edge_id]]
        return {
            "edge_id": int(edge_id),
            "ts": int(row["ts"]),
            "src": str(row["src"]),
            "dst": str(row["dst"]),
            "amount_usd": round(float(row["amount_usd"]), 2),
            "payment_format": str(row["payment_format"]),
            "pay_currency": str(row["pay_currency"]),
            "score": round(float(self.scores.loc[edge_id]), 5),
            "threshold": round(self.threshold, 5),
            "model_decision": "alert" if self.scores.loc[edge_id] >= self.threshold else "pass",
            "reasons": reason_codes(self.booster, X, 5)[0],
            "context": {
                k: _jsonable(round(float(X.iloc[0][k]), 3)) if pd.notna(X.iloc[0][k]) else None
                for k in (
                    "src_out_distinct",
                    "dst_in_distinct",
                    "src_in_amt_24h",
                    "src_passthrough_24h",
                    "reverse_n_prev",
                    "pair_n_prev",
                )
            },
        }


@dataclass
class ToolSpec:
    name: str
    description: str
    args: dict[str, str]
    fn: Callable = field(repr=False)


class Toolkit:
    """The investigator's tools. All return small JSON-ready dicts."""

    def __init__(
        self,
        ws: Workspace,
        graph_queries=None,
        label_delay_days: float = 7.0,
        library_negatives: int = 20,
        seed: int = 0,
    ):
        self.ws, self.gq = ws, graph_queries
        self.label_delay = int(label_delay_days * DAY)
        self._build_library(library_negatives, seed)
        self.specs: dict[str, ToolSpec] = {
            s.name: s
            for s in (
                ToolSpec(
                    "account_profile",
                    "Activity summary of one account: counts, USD in/out, distinct "
                    "counterparties, payment formats, first/last activity.",
                    {"account": "account id"},
                    self.account_profile,
                ),
                ToolSpec(
                    "find_patterns",
                    "Mine laundering motifs (fan-in/out, cycles, scatter-gather, "
                    "gather-scatter) around an account; returns the exact transfers.",
                    {"account": "account id"},
                    self.find_patterns,
                ),
                ToolSpec(
                    "graph_neighbors",
                    "Most recent transfers to and from an account, with model scores.",
                    {"account": "account id", "limit": "max transfers (default 20)"},
                    self.graph_neighbors,
                ),
                ToolSpec(
                    "money_path",
                    "Shortest time-ordered chain of transfers from one account to another.",
                    {"src": "start account", "dst": "end account"},
                    self.money_path,
                ),
                ToolSpec(
                    "similar_cases",
                    "Nearest confirmed past cases (by graph features) with their outcome.",
                    {"edge_id": "transfer id of the alert", "k": "how many (default 5)"},
                    self.similar_cases,
                ),
                ToolSpec(
                    "score_transaction",
                    "Model score, threshold and top reason codes for a transfer id.",
                    {"edge_id": "transfer id"},
                    self.score_transaction,
                ),
            )
        }

    # ------------------------------------------------------------------ plumbing
    def describe(self) -> list[dict]:
        return [
            {"name": s.name, "description": s.description, "args": s.args}
            for s in self.specs.values()
        ]

    def call(self, name: str, args: dict, as_of: int | None = None) -> dict:
        if name not in self.specs:
            return {"error": f"unknown tool {name!r}; available: {sorted(self.specs)}"}
        try:
            return self.specs[name].fn(**(args or {}), as_of=as_of)
        except TypeError as e:
            return {"error": f"bad arguments for {name}: {e}"}
        except KeyError as e:
            return {"error": f"not found: {e}"}

    def _visible(self, as_of: int | None) -> pd.DataFrame:
        e = self.ws.edges
        return e if as_of is None else e[e["ts"] <= as_of]

    def _scored(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.assign(score=self.ws.scores.reindex(df["edge_id"]).round(4).to_numpy())

    # ------------------------------------------------------------------ tools
    def account_profile(self, account: str, as_of: int | None = None) -> dict:
        e = self._visible(as_of)
        account = str(account)
        out, inc = e[e["src"] == account], e[e["dst"] == account]
        if out.empty and inc.empty:
            return {"account": account, "error": "no visible activity"}
        both = pd.concat([out, inc])
        return {
            "account": account,
            "bank": str((out["src_bank"] if len(out) else inc["dst_bank"]).iloc[0]),
            "n_sent": len(out),
            "n_received": len(inc),
            "usd_sent": round(float(out["amount_usd"].sum()), 2),
            "usd_received": round(float(inc["amount_usd"].sum()), 2),
            "distinct_receivers": int(out["dst"].nunique()),
            "distinct_senders": int(inc["src"].nunique()),
            "payment_formats": both["payment_format"].astype(str).value_counts().head(4).to_dict(),
            "currencies": both["pay_currency"].astype(str).value_counts().head(3).to_dict(),
            "first_ts": int(both["ts"].min()),
            "last_ts": int(both["ts"].max()),
            "max_model_score": round(float(self.ws.scores.reindex(both["edge_id"]).max()), 4),
        }

    def find_patterns(self, account: str, as_of: int | None = None) -> dict:
        e = self._visible(as_of)
        around = as_of if as_of is not None else int(e["ts"].max())
        res = explain_account(e, str(account), around_ts=around, days=14)
        findings = res["findings"][:5]
        for f in findings:  # keep the payload small: at most 25 cited transfers per finding
            f["n_edges"] = len(f["edge_ids"])
            f["edge_ids"] = f["edge_ids"][:25]
            f["accounts"] = f["accounts"][:15]
            f.pop("extra", None)
        return {
            "account": str(account),
            "subgraph_edges": len(res["subgraph"]),
            "findings": findings,
        }

    def graph_neighbors(self, account: str, limit: int = 20, as_of: int | None = None) -> dict:
        account, limit = str(account), int(min(max(int(limit), 1), 100))
        cols = ["edge_id", "ts", "src", "dst", "amount_usd", "payment_format", "score"]
        if self.gq is not None:
            rows = self.gq.neighbourhood(account, t1=as_of or 2**62, limit=limit)
            return {"account": account, "source": "neo4j", "transfers": rows[-limit:]}
        e = self._visible(as_of)
        sub = e[(e["src"] == account) | (e["dst"] == account)].tail(limit)
        sub = self._scored(sub)
        sub["amount_usd"] = sub["amount_usd"].round(2)
        return {"account": account, "source": "pandas", "transfers": _records(sub, cols)}

    def money_path(self, src: str, dst: str, as_of: int | None = None, max_hops: int = 6) -> dict:
        src, dst = str(src), str(dst)
        if self.gq is not None:
            rows = self.gq.money_path(src, dst, max_hops)
            return {"src": src, "dst": dst, "source": "neo4j", "paths": rows}
        e = self._visible(as_of)
        if as_of is not None:
            e = e[e["ts"] >= as_of - 14 * DAY]
        g = nx.DiGraph()
        for r in e[["src", "dst", "edge_id"]].itertuples(index=False):
            g.add_edge(r.src, r.dst, edge_id=int(r.edge_id))
        if src not in g or dst not in g:
            return {"src": src, "dst": dst, "found": False}
        try:
            path = nx.shortest_path(g, src, dst)
        except nx.NetworkXNoPath:
            return {"src": src, "dst": dst, "found": False}
        if len(path) - 1 > max_hops:
            return {"src": src, "dst": dst, "found": False, "note": "longer than max_hops"}
        ids = [g[a][b]["edge_id"] for a, b in zip(path, path[1:], strict=False)]
        return {"src": src, "dst": dst, "found": True, "accounts": path, "edge_ids": ids}

    def score_transaction(self, edge_id: int, as_of: int | None = None) -> dict:
        c = self.ws.case(int(edge_id))
        if as_of is not None and c["ts"] > as_of:
            return {"error": "transfer is in the future of this investigation"}
        return {k: c[k] for k in ("edge_id", "score", "threshold", "model_decision", "reasons")}

    # ------------------------------------------------------------------ case library
    def _build_library(self, negatives_per_positive: int, seed: int) -> None:
        """Standardised graph-feature vectors of labelled cases (all positives + a sample of
        negatives). A numpy stand-in for a vector store such as pgvector."""
        lab = self.ws.labels
        if lab.empty:
            self._lib = None
            return
        rng = np.random.default_rng(seed)
        pos = lab.index[lab.to_numpy() == 1].to_numpy()
        neg = lab.index[lab.to_numpy() == 0].to_numpy()
        n_neg = min(len(neg), max(200, negatives_per_positive * len(pos)))
        ids = np.concatenate([pos, rng.choice(neg, n_neg, replace=False)])
        cols = [c for c in GRAPH_FEATURES if c in self.ws.X.columns]
        M = np.log1p(np.abs(self.ws.X.loc[ids, cols].astype(float).fillna(0).to_numpy()))
        self._mu, self._sd = M.mean(0), M.std(0) + 1e-6
        self._lib = {
            "ids": ids,
            "M": (M - self._mu) / self._sd,
            "ts": self.ws.by_id.loc[ids, "ts"].to_numpy(),
            "cols": cols,
        }

    def similar_cases(self, edge_id: int, k: int = 5, as_of: int | None = None) -> dict:
        if self._lib is None:
            return {"edge_id": int(edge_id), "cases": [], "note": "no labelled history"}
        edge_id, k = int(edge_id), int(min(max(int(k), 1), 20))
        ts = int(self.ws.by_id.loc[edge_id, "ts"])
        lib = self._lib
        ok = (lib["ts"] <= ts - self.label_delay) & (lib["ids"] != edge_id)
        if not ok.any():
            return {"edge_id": edge_id, "cases": [], "note": "no case closed before this alert"}
        q = np.log1p(np.abs(self.ws.X.loc[[edge_id], lib["cols"]].astype(float).fillna(0)))
        q = ((q.to_numpy() - self._mu) / self._sd)[0]
        d = np.linalg.norm(lib["M"][ok] - q, axis=1)
        order = np.argsort(d)[:k]
        ids = lib["ids"][ok][order]
        cases = [
            {
                "edge_id": int(i),
                "distance": round(float(dd), 3),
                "outcome": "laundering" if self.ws.labels.loc[i] == 1 else "legit",
                "typology": self.ws.patterns.get(i, "NONE") if self.ws.labels.loc[i] == 1 else None,
            }
            for i, dd in zip(ids, d[order], strict=True)
        ]
        share = float(np.mean([c["outcome"] == "laundering" for c in cases]))
        return {"edge_id": edge_id, "cases": cases, "laundering_share": round(share, 2)}
