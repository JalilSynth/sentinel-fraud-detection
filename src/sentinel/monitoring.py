"""Prometheus metrics for the scorer, the API and the agents.

Grafana reads them (``docker compose --profile monitoring up -d``, dashboard provisioned from
``monitoring/grafana``). Everything is a no-op if ``prometheus_client`` is not installed.

Metric names follow Prometheus conventions (``_total`` counters, ``_seconds`` histograms):

==========================================  ===============================================
``sentinel_transfers_scored_total``         transfers scored, by decision (alert/pass)
``sentinel_score_latency_seconds``          features + model time per transfer
``sentinel_score_value``                    distribution of model scores
``sentinel_agent_cases_total``              agent cases, by route and final action
``sentinel_agent_case_seconds``             wall time per case (LLM + tools)
``sentinel_agent_llm_tokens_total``         tokens, by role, provider and direction
``sentinel_agent_llm_calls_total``          LLM calls, by role and provider
``sentinel_agent_citations_total``          cited transfer ids, valid or hallucinated
==========================================  ===============================================
"""

from __future__ import annotations

try:
    from prometheus_client import Counter, Histogram, start_http_server
except ImportError:  # pragma: no cover - optional
    Counter = Histogram = start_http_server = None

ENABLED = Counter is not None


class _Noop:
    def labels(self, *a, **k):
        return self

    def inc(self, *a, **k):
        pass

    def observe(self, *a, **k):
        pass


def _counter(name, doc, labels=()):
    return Counter(name, doc, labels) if ENABLED else _Noop()


def _hist(name, doc, labels=(), buckets=None):
    if not ENABLED:
        return _Noop()
    return (
        Histogram(name, doc, labels, buckets=buckets) if buckets else Histogram(name, doc, labels)
    )


TRANSFERS = _counter(
    "sentinel_transfers_scored_total", "Transfers scored by the real-time model", ("decision",)
)
SCORE_LATENCY = _hist(
    "sentinel_score_latency_seconds",
    "Feature lookup + model time per transfer",
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)
SCORE_VALUE = _hist(
    "sentinel_score_value",
    "Model score distribution",
    buckets=(0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0),
)
AGENT_CASES = _counter(
    "sentinel_agent_cases_total", "Cases handled by the agents", ("band", "action", "decided_by")
)
AGENT_CASE_SECONDS = _hist(
    "sentinel_agent_case_seconds",
    "Wall time per agent case (until decision or pause)",
    buckets=(0.05, 0.1, 0.5, 1, 2.5, 5, 10, 30, 60, 120),
)
LLM_TOKENS = _counter(
    "sentinel_agent_llm_tokens_total", "LLM tokens", ("role", "provider", "direction")
)
LLM_CALLS = _counter("sentinel_agent_llm_calls_total", "LLM calls", ("role", "provider"))
CITATIONS = _counter(
    "sentinel_agent_citations_total", "Transfer ids cited in agent reports", ("kind",)
)


def record_score(score: float, decision: str, seconds: float) -> None:
    TRANSFERS.labels(decision).inc()
    SCORE_LATENCY.observe(seconds)
    SCORE_VALUE.observe(score)


def record_llm(usage: dict) -> None:
    role, prov = usage.get("role", ""), usage.get("provider", "")
    LLM_CALLS.labels(role, prov).inc()
    LLM_TOKENS.labels(role, prov, "input").inc(usage.get("prompt_tokens", 0))
    LLM_TOKENS.labels(role, prov, "output").inc(usage.get("completion_tokens", 0))


def record_case(band: str, action: str, decided_by: str, seconds: float, citations: dict) -> None:
    AGENT_CASES.labels(
        band, action, "human" if decided_by not in ("gate", "triage", "agents") else decided_by
    ).inc()
    AGENT_CASE_SECONDS.observe(seconds)
    if citations:
        CITATIONS.labels("valid").inc(citations.get("valid", 0))
        CITATIONS.labels("hallucinated").inc(citations.get("hallucinated", 0))


def serve(port: int) -> bool:
    """Expose ``/metrics`` on ``port`` (background thread). Returns False if unavailable."""
    if not ENABLED or not port:
        return False
    start_http_server(port)
    return True
