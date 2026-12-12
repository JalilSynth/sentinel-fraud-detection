"""Optional Langfuse tracing. Everything here is a no-op unless Langfuse is installed and
``LANGFUSE_PUBLIC_KEY`` / ``LANGFUSE_SECRET_KEY`` are set (``LANGFUSE_HOST`` for a self-hosted
server; the free Cloud Hobby plan works too).

Each case becomes one trace (session = case id) with the LangGraph nodes as spans (through the
LangChain callback handler), every LLM call as a *generation* with model, tokens and latency,
and every tool call as a *tool* observation.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any


class Tracer:
    def __init__(self, enabled: bool | None = None):
        self.client = None
        if enabled is False:
            return
        if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
            return
        try:
            from langfuse import get_client
        except ImportError:  # pragma: no cover - optional extra
            return
        self.client = get_client()

    @property
    def enabled(self) -> bool:
        return self.client is not None

    @contextmanager
    def case(self, case_id: str, input: Any = None, tags: list[str] | None = None):
        if not self.enabled:
            yield None
            return
        from langfuse import propagate_attributes

        with (
            self.client.start_as_current_observation(
                name="investigate-case", as_type="agent", input=input
            ) as span,
            propagate_attributes(session_id=case_id, tags=tags or ["sentinel", "phase3"]),
        ):
            yield span

    def generation(self, name: str, model: str, input: Any, output: Any, usage: dict) -> None:
        if not self.enabled:
            return
        with self.client.start_as_current_observation(
            name=name,
            as_type="generation",
            model=model,
            input=input,
            output=output,
            usage_details={
                "input": int(usage.get("prompt_tokens", 0)),
                "output": int(usage.get("completion_tokens", 0)),
            },
            metadata={"provider": usage.get("provider"), "latency_ms": usage.get("latency_ms")},
        ):
            pass

    def tool(self, name: str, input: Any, output: Any) -> None:
        if not self.enabled:
            return
        with self.client.start_as_current_observation(
            name=name, as_type="tool", input=input, output=output
        ):
            pass

    def score(self, case_id: str, name: str, value: float, comment: str = "") -> None:
        """Attach an evaluation score (e.g. the LLM judge) to the case's session."""
        if self.enabled:
            self.client.create_score(
                name=name, value=float(value), session_id=case_id, comment=comment or None
            )

    def callbacks(self) -> list:
        if not self.enabled:
            return []
        try:
            from langfuse.langchain import CallbackHandler
        except ImportError:  # pragma: no cover
            return []
        return [CallbackHandler()]

    def flush(self) -> None:
        if self.enabled:
            self.client.flush()
