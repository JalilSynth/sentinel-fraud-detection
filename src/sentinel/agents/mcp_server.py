"""``sentinel-mcp``: the investigation toolkit as a Model Context Protocol server.

Any MCP client (Claude Desktop, Cursor, VS Code, an IDE agent, or your own LangGraph agent)
can score transfers, mine laundering motifs, open cases, run the agent team and approve or
reject its recommendation. Run it with::

    sentinel mcp-serve --data data/aml-synthetic/SYNTH_Trans.csv --artifacts artifacts/aml-synthetic
    sentinel mcp-serve ... --transport streamable-http --port 8765   # http://localhost:8765/mcp

Tools are thin wrappers around :class:`~sentinel.agents.tools.Toolkit`,
:class:`~sentinel.agents.cases.CaseStore` and :class:`~sentinel.agents.graph.Investigator`,
so the agents and outside clients share exactly one implementation.
"""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from sentinel import __version__
from sentinel.agents.graph import Investigator
from sentinel.agents.schemas import AnalystDecision

INSTRUCTIONS = (
    "Sentinel investigates money-laundering alerts on a transfer graph (IBM AMLworld schema). "
    "Start with list_alerts, look at a transfer with score_transaction, dig with "
    "account_profile, find_patterns, graph_neighbors, money_path and similar_cases, or let "
    "the agent team do it with investigate_case. Blocking an account always needs "
    "review_case with an analyst decision."
)


def build_server(inv: Investigator, name: str = "sentinel-mcp") -> MCPServer:
    tk, ws, store = inv.tk, inv.tk.ws, inv.store
    server = MCPServer(name, instructions=INSTRUCTIONS, version=__version__)

    @server.tool()
    def list_alerts(band: str = "gray", limit: int = 20) -> dict:
        """Alerts by model score. band: 'gray' (model unsure, the agents' queue), 'above'
        (confident alerts) or 'all' (everything at or above the gray zone)."""
        zone = inv.zone
        items = ws.alerts(zone, band=band, limit=max(1, min(int(limit), 200)))
        keep = ("edge_id", "ts", "src", "dst", "amount_usd", "score", "model_decision")
        return {
            "gray_zone": {"low": zone.low, "high": zone.high},
            "threshold": ws.threshold,
            "alerts": [{k: a[k] for k in keep} for a in items],
        }

    @server.tool()
    def score_transaction(edge_id: int) -> dict:
        """Model score, decision threshold, top reason codes (TreeSHAP) and graph context of
        one transfer."""
        return ws.case(int(edge_id))

    @server.tool()
    def account_profile(account: str, as_of: int | None = None) -> dict:
        """Activity summary of an account up to `as_of` (Unix seconds; default: all data)."""
        return tk.account_profile(account, as_of=as_of)

    @server.tool()
    def find_patterns(account: str, as_of: int | None = None) -> dict:
        """Laundering motifs through an account (fan-in/out, cycle, scatter-gather,
        gather-scatter) with the exact transfer ids that form them."""
        return tk.find_patterns(account, as_of=as_of)

    @server.tool()
    def graph_neighbors(account: str, limit: int = 20, as_of: int | None = None) -> dict:
        """Most recent transfers to and from an account, with model scores."""
        return tk.graph_neighbors(account, limit=limit, as_of=as_of)

    @server.tool()
    def money_path(src: str, dst: str, as_of: int | None = None) -> dict:
        """Shortest chain of transfers from `src` to `dst`."""
        return tk.money_path(src, dst, as_of=as_of)

    @server.tool()
    def similar_cases(edge_id: int, k: int = 5) -> dict:
        """Nearest confirmed past cases (closed before this transfer) and their outcomes."""
        return tk.similar_cases(edge_id, k=k)

    @server.tool()
    def open_case(edge_id: int) -> dict:
        """Open a case for manual investigation (no agents)."""
        c = ws.case(int(edge_id))
        return {"case_id": store.open_case(int(edge_id), c["score"]), "status": "open"}

    @server.tool()
    def investigate_case(edge_id: int) -> dict:
        """Run the agent team (triage, investigator, report writer) on a transfer. Returns the
        decision, or the SAR draft waiting for review_case when the agents recommend a block."""
        res = inv.start(int(edge_id))
        st = res["state"]
        return {
            "case_id": res["case_id"],
            "status": res["status"],
            "llm": inv.llm.name,
            "triage": st.get("triage"),
            "summary": st.get("summary"),
            "report": st.get("report"),
            "citations": st.get("citations"),
            "final": st.get("final"),
            "tool_calls": [{"tool": e["tool"], "args": e["args"]} for e in st.get("evidence", [])],
        }

    @server.tool()
    def review_case(case_id: str, decision: str, analyst: str, note: str = "") -> dict:
        """Approve or reject the agents' block recommendation for a paused case.
        decision: 'approve' or 'reject'."""
        row = store.get(case_id)
        if row is None:
            return {"error": f"unknown case {case_id}"}
        if row["status"] != "pending_review":
            return {"error": f"case {case_id} is {row['status']}, not pending_review"}
        res = inv.resume(case_id, AnalystDecision(decision=decision, analyst=analyst, note=note))
        return {"case_id": case_id, "status": res["status"], "final": res["state"].get("final")}

    @server.tool()
    def get_case(case_id: str) -> dict:
        """A case with its report, decision and full audit trail."""
        row = store.get(case_id)
        if row is None:
            return {"error": f"unknown case {case_id}"}
        return {**row, "audit": store.audit(case_id)}

    @server.tool()
    def list_cases(status: str | None = None, limit: int = 20) -> dict:
        """Recent cases, optionally filtered by status (open, pending_review, closed,
        approved, rejected)."""
        return {"cases": store.list(status, limit)}

    @server.prompt()
    def investigate_alert(edge_id: int) -> str:
        """A ready-made instruction for an MCP client's own model to investigate an alert."""
        return (
            f"Investigate transfer {edge_id} for money laundering. Call score_transaction "
            "first, then account_profile and find_patterns on both accounts, similar_cases, "
            "and money_path if a cycle or chain seems likely. Cite transfer ids for every "
            "claim. Recommend close, monitor, or block_and_file_sar; never block without "
            "review_case and a named analyst."
        )

    return server
