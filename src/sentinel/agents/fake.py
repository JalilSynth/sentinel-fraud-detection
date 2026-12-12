"""A deterministic stand-in for an LLM, so tests and CI run offline at $0.

It reads the structured ``context`` the graph passes along with each prompt and applies
transparent rules (the same red flags a junior analyst would check). Its evaluation numbers
are therefore a **rules baseline**, not an LLM result: run ``sentinel agent-eval --llm ollama``
or ``--llm groq`` for the real thing.
"""

from __future__ import annotations

import json

from sentinel.agents.llm import LLMResult
from sentinel.agents.schemas import (
    EvidenceItem,
    InvestigationSummary,
    InvestigatorStep,
    SarReport,
    TriageDecision,
)

STRONG = ("CYCLE", "SCATTER-GATHER", "GATHER-SCATTER")


def _flags(case: dict) -> list[str]:
    c = case.get("context") or {}
    flags = []
    if (c.get("src_passthrough_24h") or 0) > 0.5:
        flags.append("money passes through the sender within 24h")
    if (c.get("reverse_n_prev") or 0) > 0:
        flags.append("receiver sent money back to the sender before")
    if (c.get("dst_in_distinct") or 0) >= 5:
        flags.append("receiver collects from many senders")
    if (c.get("src_out_distinct") or 0) >= 5:
        flags.append("sender pays many receivers")
    return flags


def _findings(evidence: list[dict]) -> list[dict]:
    out = []
    for step in evidence:
        if step.get("tool") == "find_patterns":
            out += step.get("output", {}).get("findings", [])
    return out


class FakeLLM:
    name = "fake:rules"

    def __init__(self, triage_close_below: float | None = None):
        self.triage_close_below = triage_close_below

    def _result(self, obj, messages) -> LLMResult:
        prompt_chars = sum(len(m.get("content", "")) for m in messages)
        raw = obj.model_dump_json()
        return LLMResult(
            obj, raw, "fake", "rules", prompt_chars // 4, len(raw) // 4, 0.0, [self.name]
        )

    def generate(self, messages, schema, *, role="", context=None) -> LLMResult:
        ctx = context or {}
        case = ctx.get("case", {})
        if schema is TriageDecision:
            flags = _flags(case)
            zone = ctx.get("zone", {})
            mid = (zone.get("low", 0) + zone.get("high", 1)) / 2
            if len(flags) >= 2:
                action = "escalate"
            elif flags or case.get("score", 0) >= mid:
                action = "investigate"
            else:
                action = "close"
            obj = TriageDecision(
                action=action,
                red_flags=flags,
                rationale=f"{len(flags)} red flags, score {case.get('score')} in the gray zone.",
            )
        elif schema is InvestigatorStep:
            done = {
                (s["tool"], json.dumps(s.get("args", {}), sort_keys=True))
                for s in ctx.get("evidence", [])
            }
            plan = [
                ("find_patterns", {"account": case.get("dst")}),
                ("similar_cases", {"edge_id": case.get("edge_id"), "k": 5}),
            ]
            nxt = next(
                ((t, a) for t, a in plan if (t, json.dumps(a, sort_keys=True)) not in done), None
            )
            obj = (
                InvestigatorStep(
                    thought="Check the next standard source.", action=nxt[0], args=nxt[1]
                )
                if nxt
                else InvestigatorStep(thought="Enough evidence.", action="finish")
            )
        elif schema is InvestigationSummary:
            ev = ctx.get("evidence", [])
            fnd = _findings(ev)
            sim = next((s["output"] for s in ev if s.get("tool") == "similar_cases"), {})
            share = sim.get("laundering_share", 0) or 0
            strong = [f for f in fnd if f["pattern"] in STRONG]
            top = (strong or fnd or [None])[0]
            risk = (
                "high"
                if strong or (fnd and share >= 0.6)
                else "medium"
                if fnd or share >= 0.6
                else "low"
            )
            items = [
                EvidenceItem(claim=f"{f['pattern']}: {f['detail']}", edge_ids=f["edge_ids"][:10])
                for f in (strong or fnd)[:3]
            ]
            if share:
                items.append(
                    EvidenceItem(
                        claim=f"{share:.0%} of the most similar past cases were laundering"
                    )
                )
            obj = InvestigationSummary(
                suspected_typology=top["pattern"] if top else "NONE",
                risk_level=risk,
                key_evidence=items,
            )
        elif schema is SarReport:
            summ = ctx.get("summary", {})
            risk = summ.get("risk_level", "low")
            cited = sorted({i for e in summ.get("key_evidence", []) for i in e.get("edge_ids", [])})
            cited = sorted({*cited, case.get("edge_id")} - {None})
            action = {"high": "block_and_file_sar", "medium": "monitor"}.get(risk, "close")
            obj = SarReport(
                title=f"{summ.get('suspected_typology', 'NONE')} activity around {case.get('src')}",
                subject_accounts=[a for a in (case.get("src"), case.get("dst")) if a],
                typology=summ.get("suspected_typology", "NONE"),
                narrative=" ".join(e.get("claim", "") for e in summ.get("key_evidence", []))
                + f" Alert transfer [{case.get('edge_id')}].",
                cited_edge_ids=cited,
                total_usd=float(case.get("amount_usd", 0.0)),
                recommended_action=action,
                confidence={"high": 0.8, "medium": 0.5}.get(risk, 0.3),
            )
        elif schema.__name__ == "JudgeVerdict":
            rep, cit = ctx.get("report", {}), ctx.get("citations", {})
            issues = []
            grounded = 5
            if cit.get("hallucinated"):
                grounded -= 2
                issues.append(f"{cit['hallucinated']} cited transfer ids not in the case file")
            if not rep.get("cited_edge_ids"):
                grounded -= 2
                issues.append("no transfer ids cited")
            complete = 4 if len(rep.get("narrative", "")) > 80 else 2
            if complete < 4:
                issues.append("narrative is very short")
            blocks = rep.get("recommended_action") == "block_and_file_sar"
            actionable = 4 if (rep.get("typology") != "NONE") == blocks else 2
            obj = schema(
                grounded=max(grounded, 1), complete=complete, actionable=actionable, issues=issues
            )
        else:  # pragma: no cover - only the schemas above are used
            raise ValueError(f"FakeLLM cannot produce {schema.__name__}")
        return self._result(obj, messages)
