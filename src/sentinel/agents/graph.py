"""The investigation graph (LangGraph).

::

    gate ──below──────────────────────────────────────────────┐
     │ gray        above (skip triage)                         │
     ▼              │                                          │
   triage ──close───┼─────────────────────────────────────────►│
     │ investigate  ▼                                          ▼
     └────────► collect ─► investigator ⇄ run_tool          finalize
                                │ finish                       ▲
                                ▼                              │
                           summarize ─► write_report ─close/monitor
                                             │ block_and_file_sar
                                             ▼
                                        human_review (interrupt) ─┘

* ``gate`` is plain code: the LLM never sees transfers the model is sure about.
* ``investigator`` ⇄ ``run_tool`` is a tool loop with a step budget.
* ``write_report`` drops any cited transfer id that the tools never returned (hallucinated
  citations are counted, see :mod:`sentinel.agents.evaluate`).
* ``human_review`` pauses with ``interrupt()``; the run resumes with an
  :class:`~sentinel.agents.schemas.AnalystDecision`. State is checkpointed per case
  (SQLite on disk, or memory), so a review can happen hours later in another process.
"""

from __future__ import annotations

import json
import operator
import time
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from sentinel import monitoring
from sentinel.agents import prompts
from sentinel.agents.cases import CaseStore
from sentinel.agents.llm import LLM, LLMError
from sentinel.agents.schemas import (
    AnalystDecision,
    InvestigationSummary,
    InvestigatorStep,
    SarReport,
    TriageDecision,
)
from sentinel.agents.tools import GrayZone, Toolkit
from sentinel.agents.tracing import Tracer


class CaseState(TypedDict, total=False):
    case_id: str
    case: dict
    as_of: int
    zone: dict
    band: str
    triage: dict
    evidence: Annotated[list[dict], operator.add]
    steps: int
    pending: dict
    summary: dict
    report: dict
    citations: dict
    review: dict
    final: dict
    usage: Annotated[list[dict], operator.add]
    errors: Annotated[list[str], operator.add]
    started: float


def evidence_edge_ids(state: CaseState) -> set[int]:
    """Every transfer id that the case or a tool output mentions."""
    ids = {int(state["case"]["edge_id"])}

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k in ("edge_id", "edge_ids"):
                    for x in v if isinstance(v, list) else [v]:
                        if isinstance(x, int | float) and not isinstance(x, bool):
                            ids.add(int(x))
                else:
                    walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk([e.get("output") for e in state.get("evidence", [])])
    return ids


class Investigator:
    """Builds and runs the graph. One instance serves many cases."""

    def __init__(
        self,
        toolkit: Toolkit,
        llm: LLM,
        store: CaseStore | None = None,
        zone: GrayZone | None = None,
        horizon_hours: float = 24.0,
        max_steps: int = 4,
        checkpoint: str | Path | None = None,
        tracer: Tracer | None = None,
    ):
        self.tk, self.llm = toolkit, llm
        self.store = store or CaseStore()
        self.zone = zone or toolkit.ws.gray_zone()
        self.horizon = int(horizon_hours * 3600)
        self.max_steps = max_steps
        self.tracer = tracer or Tracer()
        self.checkpointer = self._checkpointer(checkpoint)
        self.graph = self._build().compile(checkpointer=self.checkpointer)

    # ------------------------------------------------------------------ setup
    @staticmethod
    def _checkpointer(path):
        if path is None:
            from langgraph.checkpoint.memory import InMemorySaver

            return InMemorySaver()
        import sqlite3

        from langgraph.checkpoint.sqlite import SqliteSaver

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        return SqliteSaver(sqlite3.connect(str(path), check_same_thread=False))

    def _build(self) -> StateGraph:
        g = StateGraph(CaseState)
        for name in (
            "gate",
            "triage",
            "collect",
            "investigator",
            "run_tool",
            "summarize",
            "write_report",
            "human_review",
            "finalize",
        ):
            g.add_node(name, getattr(self, f"_{name}"))
        g.add_edge(START, "gate")
        g.add_conditional_edges(
            "gate",
            lambda s: {"below": "finalize", "above": "collect", "gray": "triage"}[s["band"]],
            ["finalize", "collect", "triage"],
        )
        g.add_conditional_edges(
            "triage",
            lambda s: "finalize" if s["triage"]["action"] == "close" else "collect",
            ["finalize", "collect"],
        )
        g.add_edge("collect", "investigator")
        g.add_conditional_edges(
            "investigator",
            lambda s: "summarize" if s["pending"].get("action") == "finish" else "run_tool",
            ["summarize", "run_tool"],
        )
        g.add_edge("run_tool", "investigator")
        g.add_edge("summarize", "write_report")
        g.add_conditional_edges(
            "write_report",
            lambda s: (
                "human_review"
                if s["report"]["recommended_action"] == "block_and_file_sar"
                else "finalize"
            ),
            ["human_review", "finalize"],
        )
        g.add_edge("human_review", "finalize")
        g.add_edge("finalize", END)
        return g

    # ------------------------------------------------------------------ helpers
    def _ask(self, role: str, system: str, user: str, schema, context: dict):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        res = self.llm.generate(messages, schema, role=role, context=context)
        usage = res.usage(role)
        monitoring.record_llm(usage)
        self.tracer.generation(role, res.model, messages, res.parsed.model_dump(), usage)
        return res.parsed, usage

    def _tool(self, state: CaseState, tool: str, args: dict) -> dict:
        t0 = time.perf_counter()
        out = self.tk.call(tool, args, as_of=state["as_of"])
        self.tracer.tool(tool, args, out)
        return {
            "tool": tool,
            "args": args,
            "output": out,
            "ms": round((time.perf_counter() - t0) * 1_000, 1),
        }

    def _ctx(self, state: CaseState, **extra) -> dict:
        return {"case": state["case"], "zone": state["zone"], **extra}

    # ------------------------------------------------------------------ nodes
    def _gate(self, state: CaseState) -> dict:
        band = self.zone.band(state["case"]["score"])
        out: dict[str, Any] = {"band": band}
        if band == "above":
            out["triage"] = {
                "action": "escalate",
                "red_flags": ["score above the gray zone"],
                "rationale": "The model is confident; investigate without LLM triage.",
                "by": "gate",
            }
        return out

    def _triage(self, state: CaseState) -> dict:
        user = prompts.render("Alert to triage:", state["case"])
        try:
            dec, usage = self._ask("triage", prompts.TRIAGE, user, TriageDecision, self._ctx(state))
        except LLMError as e:  # degrade safely: an unreachable model never closes a case
            return {
                "triage": {
                    "action": "investigate",
                    "rationale": "LLM unavailable",
                    "by": "fallback",
                },
                "errors": [f"triage: {e}"],
            }
        return {"triage": {**dec.model_dump(), "by": "llm"}, "usage": [usage]}

    def _collect(self, state: CaseState) -> dict:
        src = state["case"]["src"]
        ev = [
            self._tool(state, "account_profile", {"account": src}),
            self._tool(state, "find_patterns", {"account": src}),
        ]
        return {"evidence": ev, "steps": 0}

    def _investigator(self, state: CaseState) -> dict:
        if state.get("steps", 0) >= self.max_steps:
            return {"pending": {"action": "finish", "thought": "step budget reached"}}
        user = "\n\n".join(
            [
                prompts.render("Alert:", state["case"]),
                prompts.render("Available tools:", {"tools": self.tk.describe()}),
                "Case file so far (tool calls and outputs):\n"
                + "\n".join(
                    f"- {e['tool']}({json.dumps(e['args'])}) -> {prompts.clip(e['output'], 2500)}"
                    for e in state.get("evidence", [])
                ),
                f"Steps used: {state.get('steps', 0)} of {self.max_steps}.",
            ]
        )
        try:
            step, usage = self._ask(
                "investigator",
                prompts.INVESTIGATOR,
                user,
                InvestigatorStep,
                self._ctx(state, evidence=state.get("evidence", [])),
            )
        except LLMError as e:
            return {"pending": {"action": "finish"}, "errors": [f"investigator: {e}"]}
        return {"pending": step.model_dump(), "usage": [usage]}

    def _run_tool(self, state: CaseState) -> dict:
        p = state["pending"]
        seen = {(e["tool"], json.dumps(e["args"], sort_keys=True)) for e in state["evidence"]}
        key = (p["action"], json.dumps(p.get("args") or {}, sort_keys=True))
        if key in seen:
            entry = {
                "tool": p["action"],
                "args": p.get("args") or {},
                "output": {"note": "duplicate call, see above"},
            }
        else:
            entry = self._tool(state, p["action"], p.get("args") or {})
        return {"evidence": [entry], "steps": state.get("steps", 0) + 1}

    def _case_file(self, state: CaseState) -> str:
        return "\n\n".join(
            [
                prompts.render("Alert:", state["case"]),
                prompts.render("Triage:", state.get("triage", {})),
                "Case file:\n"
                + "\n".join(
                    f"- {e['tool']}({json.dumps(e['args'])}) -> {prompts.clip(e['output'], 3000)}"
                    for e in state.get("evidence", [])
                ),
            ]
        )

    def _summarize(self, state: CaseState) -> dict:
        summ, usage = self._ask(
            "summarize",
            prompts.SUMMARY,
            self._case_file(state),
            InvestigationSummary,
            self._ctx(state, evidence=state.get("evidence", [])),
        )
        return {"summary": summ.model_dump(), "usage": [usage]}

    def _write_report(self, state: CaseState) -> dict:
        user = (
            self._case_file(state)
            + "\n\n"
            + prompts.render("Investigator conclusion:", state["summary"])
        )
        rep, usage = self._ask(
            "writer",
            prompts.WRITER,
            user,
            SarReport,
            self._ctx(state, summary=state["summary"], evidence=state.get("evidence", [])),
        )
        known = evidence_edge_ids(state)
        cited = list(dict.fromkeys(int(i) for i in rep.cited_edge_ids))
        valid = [i for i in cited if i in known]
        report = rep.model_dump()
        report["cited_edge_ids"] = valid
        return {
            "report": report,
            "citations": {
                "cited": len(cited),
                "valid": len(valid),
                "hallucinated": len(cited) - len(valid),
            },
            "usage": [usage],
        }

    def _human_review(self, state: CaseState) -> dict:
        cid = state["case_id"]
        if self.store.get(cid)["status"] != "pending_review":  # the node re-runs on resume
            self.store.update(cid, status="pending_review", payload={"report": state["report"]})
            rec = state["report"]["recommended_action"]
            self.store.log(cid, "agents", "awaiting_review", {"recommended": rec})
        answer = interrupt(
            {
                "case_id": state["case_id"],
                "question": "Approve blocking the subject accounts and filing this SAR?",
                "report": state["report"],
                "citations": state.get("citations"),
            }
        )
        dec = AnalystDecision.model_validate(answer)
        return {"review": dec.model_dump()}

    def _finalize(self, state: CaseState) -> dict:
        review, report, triage = state.get("review"), state.get("report"), state.get("triage")
        if state.get("band") == "below":
            action, by, status = "close", "gate", "closed"
        elif report is None:
            action, by, status = "close", "triage", "closed"
        elif review is not None:
            approved = review["decision"] == "approve"
            action = "block_and_file_sar" if approved else "monitor"
            by, status = review["analyst"], "approved" if approved else "rejected"
        else:
            action, by, status = report["recommended_action"], "agents", "closed"
        usage = state.get("usage", [])
        final = {
            "action": action,
            "decided_by": by,
            "status": status,
            "suspicious": action == "block_and_file_sar",
            "agent_recommendation": report["recommended_action"]
            if report
            else (triage or {}).get("action", "close"),
            "llm_calls": len(usage),
            "prompt_tokens": sum(u["prompt_tokens"] for u in usage),
            "completion_tokens": sum(u["completion_tokens"] for u in usage),
            "llm_latency_ms": round(sum(u["latency_ms"] for u in usage), 1),
            "tool_calls": len(state.get("evidence", [])),
            "wall_ms": round((time.time() - state.get("started", time.time())) * 1_000, 1),
        }
        self.store.update(
            state["case_id"],
            status=status,
            final_action=action,
            decided_by=by,
            payload={
                k: state.get(k) for k in ("triage", "summary", "report", "citations", "review")
            }
            | {"final": final},
        )
        self.store.log(state["case_id"], by, "decided", {"action": action, "review": review})
        monitoring.record_case(
            state.get("band", ""),
            action,
            by,
            final["wall_ms"] / 1_000,
            state.get("citations") or {},
        )
        return {"final": final}

    # ------------------------------------------------------------------ public API
    def _config(self, case_id: str) -> dict:
        cfg: dict = {"configurable": {"thread_id": case_id}}
        cbs = self.tracer.callbacks()
        if cbs:
            cfg["callbacks"] = cbs
        return cfg

    def _result(self, case_id: str, out: dict) -> dict:
        pending = out.get("__interrupt__")
        state = self.graph.get_state(self._config(case_id)).values
        res = {
            "case_id": case_id,
            "status": "pending_review" if pending else state.get("final", {}).get("status"),
            "state": state,
        }
        if pending:
            res["interrupt"] = pending[0].value
        return res

    def start(self, edge_id: int, case_id: str | None = None) -> dict:
        """Run a case until it finishes or pauses for a human."""
        case = self.tk.ws.case(int(edge_id))
        case_id = self.store.open_case(edge_id, case["score"], case_id)
        init: CaseState = {
            "case_id": case_id,
            "case": case,
            "as_of": case["ts"] + self.horizon,
            "zone": {"low": self.zone.low, "high": self.zone.high},
            "started": time.time(),
        }
        with self.tracer.case(case_id, input=case):
            out = self.graph.invoke(init, self._config(case_id))
        self.tracer.flush()
        return self._result(case_id, out)

    def resume(self, case_id: str, decision: AnalystDecision | dict) -> dict:
        if isinstance(decision, AnalystDecision):
            decision = decision.model_dump()
        with self.tracer.case(case_id, input={"analyst_decision": decision}):
            out = self.graph.invoke(Command(resume=decision), self._config(case_id))
        self.tracer.flush()
        return self._result(case_id, out)

    def run(self, edge_id: int, reviewer=None) -> dict:
        """Start a case and, if it pauses, ask ``reviewer(interrupt_payload)`` for a decision."""
        res = self.start(edge_id)
        if res["status"] == "pending_review" and reviewer is not None:
            res = self.resume(res["case_id"], reviewer(res["interrupt"]))
        return res
