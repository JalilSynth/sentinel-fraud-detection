"""Case management: every alert the agents touch becomes a case with an audit trail.

SQLite (standard library) so it runs anywhere with no server. The audit table answers the
governance question regulators ask: who decided what, when, and based on which evidence.
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
    case_id TEXT PRIMARY KEY,
    edge_id INTEGER NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    status TEXT NOT NULL,
    score REAL,
    final_action TEXT,
    decided_by TEXT,
    payload TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id TEXT NOT NULL,
    ts REAL NOT NULL,
    actor TEXT NOT NULL,
    event TEXT NOT NULL,
    detail TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS audit_case ON audit(case_id);
"""

STATUSES = (
    "open",  # created, agents working
    "pending_review",  # paused, waiting for a human
    "closed",  # closed without a block (auto, triage, or report)
    "approved",  # analyst approved the block + SAR
    "rejected",  # analyst rejected the recommendation
)


class CaseStore:
    def __init__(self, path: str | Path = ":memory:"):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def open_case(
        self, edge_id: int, score: float | None = None, case_id: str | None = None
    ) -> str:
        case_id = case_id or f"C-{edge_id}-{uuid.uuid4().hex[:6]}"
        now = time.time()
        self.db.execute(
            "INSERT OR IGNORE INTO cases(case_id, edge_id, created_at, updated_at, status, score)"
            " VALUES (?, ?, ?, ?, 'open', ?)",
            (case_id, int(edge_id), now, now, score),
        )
        self.db.commit()
        self.log(case_id, "system", "opened", {"edge_id": int(edge_id), "score": score})
        return case_id

    def update(
        self,
        case_id: str,
        *,
        status: str | None = None,
        final_action: str | None = None,
        decided_by: str | None = None,
        payload: dict | None = None,
    ) -> None:
        if status is not None and status not in STATUSES:
            raise ValueError(f"bad status {status!r}")
        row = self.get(case_id)
        if row is None:
            raise KeyError(case_id)
        merged = {**row["payload"], **(payload or {})}
        self.db.execute(
            "UPDATE cases SET status = coalesce(?, status), final_action = coalesce(?, "
            "final_action), decided_by = coalesce(?, decided_by), payload = ?, updated_at = ? "
            "WHERE case_id = ?",
            (
                status,
                final_action,
                decided_by,
                json.dumps(merged, default=str),
                time.time(),
                case_id,
            ),
        )
        self.db.commit()

    def log(self, case_id: str, actor: str, event: str, detail: dict | None = None) -> None:
        self.db.execute(
            "INSERT INTO audit(case_id, ts, actor, event, detail) VALUES (?, ?, ?, ?, ?)",
            (case_id, time.time(), actor, event, json.dumps(detail or {}, default=str)),
        )
        self.db.commit()

    def get(self, case_id: str) -> dict | None:
        r = self.db.execute("SELECT * FROM cases WHERE case_id = ?", (case_id,)).fetchone()
        if r is None:
            return None
        d = dict(r)
        d["payload"] = json.loads(d["payload"])
        return d

    def list(self, status: str | None = None, limit: int = 50) -> list[dict]:
        q = (
            "SELECT case_id, edge_id, status, score, final_action, decided_by, updated_at "
            "FROM cases"
        )
        args: tuple = ()
        if status:
            q += " WHERE status = ?"
            args = (status,)
        q += " ORDER BY updated_at DESC LIMIT ?"
        return [dict(r) for r in self.db.execute(q, (*args, int(limit)))]

    def audit(self, case_id: str) -> list[dict]:
        rows = self.db.execute(
            "SELECT ts, actor, event, detail FROM audit WHERE case_id = ? ORDER BY id", (case_id,)
        )
        return [{**dict(r), "detail": json.loads(r["detail"])} for r in rows]
