"""LLM-as-judge for the agents' SAR reports.

A second model (any provider, ideally a different family from the writer) grades each report
against its case file on three 1-5 scales. Scores land in the evaluation table and, when
Langfuse is configured, as scores on the case's session, so report quality can be tracked over
time next to cost and latency.

Offline, :class:`~sentinel.agents.fake.FakeLLM` grades with simple checks (citations present
and valid, narrative length, recommendation consistent with the typology) so CI exercises the
path; like the rest of the fake, those numbers are not an LLM's opinion.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from sentinel.agents import prompts
from sentinel.agents.llm import LLM, LLMError

JUDGE = (
    prompts.COMMON
    + "\n\nRole: QUALITY REVIEWER. Grade the SAR draft against the case file. grounded: are "
    "the claims supported by the tool outputs, with correct transfer ids (5 = every claim)? "
    "complete: does it cover the key evidence and the accounts involved? actionable: is the "
    "recommendation consistent with the evidence and clear for an analyst? List concrete "
    "issues. Do not re-investigate the case."
)


class JudgeVerdict(BaseModel):
    grounded: int = Field(ge=1, le=5)
    complete: int = Field(ge=1, le=5)
    actionable: int = Field(ge=1, le=5)
    issues: list[str] = Field(default_factory=list)

    @property
    def overall(self) -> float:
        return round((self.grounded + self.complete + self.actionable) / 3, 2)


def judge_case(llm: LLM, state: dict) -> dict | None:
    """Grade a finished case that has a report. Returns ``None`` when there is nothing to
    grade or the judge model is unavailable."""
    report = state.get("report")
    if not report:
        return None
    case_file = "\n".join(
        f"- {e['tool']}({e['args']}) -> {prompts.clip(e['output'], 2500)}"
        for e in state.get("evidence", [])
    )
    user = "\n\n".join(
        [
            prompts.render("Alert:", state["case"]),
            "Case file:\n" + case_file,
            prompts.render("SAR draft:", report),
        ]
    )
    messages = [{"role": "system", "content": JUDGE}, {"role": "user", "content": user}]
    ctx = {"case": state["case"], "report": report, "citations": state.get("citations") or {}}
    try:
        res = llm.generate(messages, JudgeVerdict, role="judge", context=ctx)
    except LLMError:
        return None
    v: JudgeVerdict = res.parsed
    return {**v.model_dump(), "overall": v.overall, "judge": llm.name}
