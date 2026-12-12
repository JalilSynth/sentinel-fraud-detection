"""Structured outputs. Every agent verdict is a Pydantic model, never free text."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Typology = Literal[
    "FAN-OUT",
    "FAN-IN",
    "CYCLE",
    "SCATTER-GATHER",
    "GATHER-SCATTER",
    "STACK",
    "BIPARTITE",
    "RANDOM",
    "NONE",
]
Action = Literal["close", "monitor", "block_and_file_sar"]
SUSPICIOUS_ACTIONS = {"block_and_file_sar"}


class TriageDecision(BaseModel):
    """First look at a gray-zone alert."""

    action: Literal["close", "investigate", "escalate"] = Field(
        description="close = clear false positive; investigate = gather evidence; "
        "escalate = investigate with high priority"
    )
    red_flags: list[str] = Field(
        default_factory=list, description="Short phrases naming what looks risky, if anything"
    )
    rationale: str = Field(description="One or two sentences grounded in the alert data")


class InvestigatorStep(BaseModel):
    """One step of the investigator's tool loop."""

    thought: str = Field(description="Why this step, in one sentence")
    action: str = Field(description="A tool name from the list, or 'finish' to stop")
    args: dict = Field(default_factory=dict, description="Arguments for the tool")


class EvidenceItem(BaseModel):
    claim: str = Field(description="A factual statement supported by tool output")
    edge_ids: list[int] = Field(default_factory=list, description="Transfers that support it")


class InvestigationSummary(BaseModel):
    """What the investigator concluded from the tool outputs."""

    suspected_typology: Typology
    risk_level: Literal["low", "medium", "high"]
    key_evidence: list[EvidenceItem] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)


class SarReport(BaseModel):
    """SAR-style (suspicious activity report) draft for the analyst."""

    title: str
    subject_accounts: list[str]
    typology: Typology
    narrative: str = Field(description="What happened, in plain English, citing edge ids")
    cited_edge_ids: list[int] = Field(default_factory=list)
    total_usd: float = Field(0.0, description="USD moved in the cited transfers")
    recommended_action: Action
    confidence: float = Field(ge=0.0, le=1.0)


class AnalystDecision(BaseModel):
    """The human answer that resumes a paused investigation."""

    decision: Literal["approve", "reject"]
    analyst: str = "analyst"
    note: str = ""
