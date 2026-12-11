"""Neo4j as the investigation graph: load transfers, then ask money-flow questions in Cypher.

Model::

    (:Account {id, bank})-[:TRANSFER {edge_id, ts, amount_usd, amount_paid, currency,
                                      format, is_laundering, score}]->(:Account)

Two ways in:

* :func:`load_edges` streams batches through the Bolt driver (``UNWIND``), fine for a few
  million transfers on Neo4j Community and for the ~400k-relationship cap of AuraDB Free
  (use :func:`sample_for_aura` first).
* :func:`export_admin_csv` writes CSVs for ``neo4j-admin database import full``, the fastest
  way to load all of HI-Small locally.

The query helpers (:class:`GraphQueries`) are what the phase 3 investigator agent calls as
tools: neighbourhood, time-respecting cycles, fan-in/out and money paths between accounts.

Install the driver with ``pip install -e ".[neo4j]"``; run the database with
``docker compose up neo4j`` (see ``docker-compose.yml``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sentinel.graph.amlworld import TARGET

SCHEMA = [
    "CREATE CONSTRAINT account_id IF NOT EXISTS FOR (a:Account) REQUIRE a.id IS UNIQUE",
    "CREATE INDEX transfer_ts IF NOT EXISTS FOR ()-[t:TRANSFER]-() ON (t.ts)",
    "CREATE INDEX transfer_edge IF NOT EXISTS FOR ()-[t:TRANSFER]-() ON (t.edge_id)",
]

MERGE_ACCOUNTS = """
UNWIND $rows AS r
MERGE (a:Account {id: r.id})
  ON CREATE SET a.bank = r.bank
"""

CREATE_TRANSFERS = """
UNWIND $rows AS r
MATCH (s:Account {id: r.src}), (d:Account {id: r.dst})
CREATE (s)-[:TRANSFER {edge_id: r.edge_id, ts: r.ts, amount_usd: r.amount_usd,
                       amount_paid: r.amount_paid, currency: r.currency, format: r.format,
                       is_laundering: r.is_laundering, score: r.score}]->(d)
"""

SET_SCORES = """
UNWIND $rows AS r
MATCH ()-[t:TRANSFER {edge_id: r.edge_id}]->()
SET t.score = r.score
"""


def _records(edges: pd.DataFrame, scores: pd.Series | None = None) -> list[dict]:
    sc = (
        scores.reindex(edges["edge_id"]).to_numpy()
        if scores is not None
        else np.full(len(edges), np.nan)
    )
    out = []
    for r, s in zip(edges.itertuples(index=False), sc, strict=True):
        out.append(
            {
                "edge_id": int(r.edge_id),
                "src": str(r.src),
                "dst": str(r.dst),
                "ts": int(r.ts),
                "amount_usd": float(r.amount_usd),
                "amount_paid": float(r.amount_paid),
                "currency": str(r.pay_currency),
                "format": str(r.payment_format),
                "is_laundering": int(getattr(r, TARGET)),
                "score": None if pd.isna(s) else float(s),
            }
        )
    return out


def _accounts(edges: pd.DataFrame) -> list[dict]:
    a = pd.concat(
        [
            pd.DataFrame({"id": edges["src"].astype(str), "bank": edges["src_bank"]}),
            pd.DataFrame({"id": edges["dst"].astype(str), "bank": edges["dst_bank"]}),
        ]
    ).drop_duplicates("id")
    return [
        {"id": i, "bank": None if pd.isna(b) else int(b)}
        for i, b in zip(a["id"], a["bank"], strict=True)
    ]


def load_edges(
    driver,
    edges: pd.DataFrame,
    scores: pd.Series | None = None,
    batch_size: int = 10_000,
    database: str | None = None,
    progress=None,
) -> dict[str, int]:
    """Create the schema, merge accounts and create one relationship per transfer.

    ``scores`` (indexed by ``edge_id``) stores model scores on the relationships so the
    analyst can sort by risk in Neo4j Browser or Bloom.
    """
    with driver.session(database=database) as session:
        for stmt in SCHEMA:
            session.run(stmt)
        accounts = _accounts(edges)
        for i in range(0, len(accounts), batch_size):
            session.run(MERGE_ACCOUNTS, rows=accounts[i : i + batch_size])
        n = 0
        for i in range(0, len(edges), batch_size):
            rows = _records(edges.iloc[i : i + batch_size], scores)
            session.run(CREATE_TRANSFERS, rows=rows)
            n += len(rows)
            if progress:
                progress(n)
    return {"accounts": len(accounts), "transfers": n}


def sample_for_aura(
    edges: pd.DataFrame,
    max_edges: int = 350_000,
    hops: int = 1,
    seed: int = 0,
) -> pd.DataFrame:
    """Keep every laundering transfer plus the transfers around the accounts involved, then
    top up with random background transfers, to fit AuraDB Free (200k nodes / 400k rels)."""
    bad = edges[edges[TARGET] == 1]
    accts = set(bad["src"].astype(str)) | set(bad["dst"].astype(str))
    src, dst = edges["src"].astype(str), edges["dst"].astype(str)
    keep = edges[TARGET].to_numpy() == 1
    for _ in range(hops):
        keep |= (src.isin(accts) | dst.isin(accts)).to_numpy()
        accts |= set(src[keep]) | set(dst[keep])
    picked = edges[keep]
    if len(picked) > max_edges:
        ctx = picked[picked[TARGET] == 0].sample(
            max_edges - int(picked[TARGET].sum()), random_state=seed
        )
        picked = pd.concat([picked[picked[TARGET] == 1], ctx])
    elif len(picked) < max_edges:
        rest = edges[~keep]
        picked = pd.concat(
            [picked, rest.sample(min(len(rest), max_edges - len(picked)), random_state=seed)]
        )
    return picked.sort_values("edge_id")


def export_admin_csv(
    edges: pd.DataFrame, out_dir: str | Path, scores: pd.Series | None = None
) -> dict[str, Path]:
    """CSV files for ``neo4j-admin database import full`` (see the README for the command)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    acc = pd.DataFrame(_accounts(edges)).rename(
        columns={"id": "id:ID(Account)", "bank": "bank:int"}
    )
    acc[":LABEL"] = "Account"
    acc.to_csv(out / "accounts.csv", index=False)
    rel = pd.DataFrame(_records(edges, scores)).rename(
        columns={
            "src": ":START_ID(Account)",
            "dst": ":END_ID(Account)",
            "edge_id": "edge_id:long",
            "ts": "ts:long",
            "amount_usd": "amount_usd:double",
            "amount_paid": "amount_paid:double",
            "is_laundering": "is_laundering:int",
            "score": "score:double",
        }
    )
    rel[":TYPE"] = "TRANSFER"
    rel.to_csv(out / "transfers.csv", index=False)
    return {"accounts": out / "accounts.csv", "transfers": out / "transfers.csv"}


class GraphQueries:
    """Investigation queries. Every method returns plain dicts (JSON-ready for agents)."""

    NEIGHBOURHOOD = """
    MATCH (a:Account {id: $account})-[t:TRANSFER]-(b:Account)
    WHERE t.ts >= $t0 AND t.ts <= $t1
    RETURN startNode(t).id AS src, endNode(t).id AS dst, t.edge_id AS edge_id, t.ts AS ts,
           t.amount_usd AS amount_usd, t.format AS format, t.score AS score
    ORDER BY t.ts LIMIT $limit
    """

    CYCLES = """
    MATCH p = (a:Account {id: $account})-[:TRANSFER*2..%d]->(a)
    WHERE all(t IN relationships(p) WHERE t.ts >= $t0 AND t.ts <= $t1)
      AND all(i IN range(0, size(relationships(p)) - 2)
              WHERE relationships(p)[i].ts <= relationships(p)[i + 1].ts)
    RETURN [n IN nodes(p) | n.id] AS accounts,
           [t IN relationships(p) | t.edge_id] AS edge_ids,
           reduce(s = 0.0, t IN relationships(p) | s + t.amount_usd) AS total_usd
    LIMIT $limit
    """

    FAN = """
    MATCH (a:Account {id: $account})
    OPTIONAL MATCH (a)-[t:TRANSFER]->(b:Account) WHERE t.ts >= $t0 AND t.ts <= $t1
    WITH a, count(DISTINCT b) AS fan_out, coalesce(sum(t.amount_usd), 0.0) AS out_usd
    OPTIONAL MATCH (c:Account)-[u:TRANSFER]->(a) WHERE u.ts >= $t0 AND u.ts <= $t1
    RETURN fan_out, out_usd, count(DISTINCT c) AS fan_in,
           coalesce(sum(u.amount_usd), 0.0) AS in_usd
    """

    MONEY_PATH = """
    MATCH p = shortestPath((a:Account {id: $src})-[:TRANSFER*..%d]->(b:Account {id: $dst}))
    RETURN [n IN nodes(p) | n.id] AS accounts, [t IN relationships(p) | t.edge_id] AS edge_ids
    """

    TOP_RISK = """
    MATCH (s:Account)-[t:TRANSFER]->(d:Account)
    WHERE t.score IS NOT NULL
    RETURN s.id AS src, d.id AS dst, t.edge_id AS edge_id, t.ts AS ts, t.score AS score,
           t.amount_usd AS amount_usd
    ORDER BY t.score DESC LIMIT $limit
    """

    def __init__(self, driver, database: str | None = None):
        self.driver, self.database = driver, database

    def _run(self, query: str, **params) -> list[dict]:
        with self.driver.session(database=self.database) as session:
            return [dict(r) for r in session.run(query, **params)]

    def neighbourhood(self, account: str, t0: int = 0, t1: int = 2**62, limit: int = 500):
        return self._run(self.NEIGHBOURHOOD, account=account, t0=t0, t1=t1, limit=limit)

    def cycles(self, account: str, max_len: int = 6, t0: int = 0, t1: int = 2**62, limit: int = 10):
        max_len = int(np.clip(max_len, 2, 10))  # interpolated, so keep it a small integer
        return self._run(self.CYCLES % max_len, account=account, t0=t0, t1=t1, limit=limit)

    def fan(self, account: str, t0: int = 0, t1: int = 2**62):
        rows = self._run(self.FAN, account=account, t0=t0, t1=t1)
        return rows[0] if rows else {"fan_out": 0, "out_usd": 0.0, "fan_in": 0, "in_usd": 0.0}

    def money_path(self, src: str, dst: str, max_hops: int = 6):
        max_hops = int(np.clip(max_hops, 1, 10))
        return self._run(self.MONEY_PATH % max_hops, src=src, dst=dst)

    def top_risk(self, limit: int = 20):
        return self._run(self.TOP_RISK, limit=limit)


def set_scores(
    driver, scores: pd.Series, batch_size: int = 10_000, database: str | None = None
) -> int:
    """Write model scores (indexed by ``edge_id``) onto existing relationships."""
    rows = [{"edge_id": int(k), "score": float(v)} for k, v in scores.items()]
    with driver.session(database=database) as session:
        for i in range(0, len(rows), batch_size):
            session.run(SET_SCORES, rows=rows[i : i + batch_size])
    return len(rows)
