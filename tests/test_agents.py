"""Phase 3 agents, fully offline: a deterministic fake LLM stands in for Ollama/Groq."""

import json

import pytest

pytest.importorskip("langgraph")

from sentinel.agents.cases import CaseStore  # noqa: E402
from sentinel.agents.evaluate import evaluate, golden_set, report_markdown  # noqa: E402
from sentinel.agents.fake import FakeLLM  # noqa: E402
from sentinel.agents.graph import Investigator  # noqa: E402
from sentinel.agents.llm import LLMResult  # noqa: E402
from sentinel.agents.schemas import SarReport  # noqa: E402
from sentinel.agents.tools import GrayZone, Toolkit, Workspace  # noqa: E402

APPROVE = {"decision": "approve", "analyst": "tester"}


@pytest.fixture(scope="module")
def ws(aml, aml_artifacts):
    edges, _ = aml
    return Workspace(edges, aml_artifacts[0])


@pytest.fixture(scope="module")
def tk(ws):
    return Toolkit(ws)


def _laundering_alert(ws, zone):
    for a in ws.alerts(zone, band="all", limit=2_000):
        if ws.labels[a["edge_id"]] == 1:
            return a
    pytest.skip("no laundering alert in this synthetic sample")


def test_tools_never_leak_labels(ws, tk):
    a = ws.alerts(ws.gray_zone(), band="all", limit=1)[0]
    case = ws.case(a["edge_id"])
    outputs = [case] + [
        tk.call(name, args, as_of=case["ts"] + 86_400)
        for name, args in (
            ("account_profile", {"account": case["src"]}),
            ("find_patterns", {"account": case["src"]}),
            ("graph_neighbors", {"account": case["dst"]}),
            ("score_transaction", {"edge_id": case["edge_id"]}),
        )
    ]
    blob = json.dumps(outputs, default=str)
    assert "is_laundering" not in blob and "attempt_id" not in blob
    assert "is_laundering" not in ws.edges.columns


def test_point_in_time_and_label_delay(ws, tk):
    case = ws.case(int(ws.edges["edge_id"].iloc[len(ws.edges) // 2]))
    as_of = case["ts"]
    nb = tk.graph_neighbors(case["src"], limit=100, as_of=as_of)
    assert all(t["ts"] <= as_of for t in nb["transfers"])
    sim = tk.similar_cases(case["edge_id"], k=5)
    for c in sim["cases"]:
        assert ws.by_id.loc[c["edge_id"], "ts"] <= case["ts"] - tk.label_delay
    future = int(ws.edges["edge_id"].iloc[-1])
    assert "error" in tk.score_transaction(future, as_of=as_of)
    assert "error" in tk.call("no_such_tool", {})


def test_gate_closes_below_without_llm(tk):
    inv = Investigator(tk, FakeLLM(), zone=GrayZone(low=0.99, high=0.999))
    eid = int(tk.ws.scores.idxmin())
    res = inv.start(eid)
    f = res["state"]["final"]
    assert f["action"] == "close" and f["decided_by"] == "gate" and f["llm_calls"] == 0


def test_block_needs_human_and_survives_restart(tk, tmp_path):
    zone = GrayZone(low=0.0, high=0.0)  # everything skips triage: force an investigation
    store, ckpt = tmp_path / "cases.db", tmp_path / "ckpt.db"
    alert = _laundering_alert(tk.ws, zone)
    inv = Investigator(tk, FakeLLM(), store=CaseStore(store), zone=zone, checkpoint=ckpt)
    res = inv.start(alert["edge_id"])
    if res["status"] != "pending_review":
        pytest.skip("the rules baseline did not recommend a block for this alert")
    assert res["interrupt"]["report"]["recommended_action"] == "block_and_file_sar"
    assert CaseStore(store).get(res["case_id"])["status"] == "pending_review"

    # a new process: fresh objects, same files
    inv2 = Investigator(tk, FakeLLM(), store=CaseStore(store), zone=zone, checkpoint=ckpt)
    out = inv2.resume(res["case_id"], {"decision": "reject", "analyst": "amo", "note": "known"})
    assert out["status"] == "rejected"
    assert out["state"]["final"]["action"] == "monitor"
    events = [a["event"] for a in inv2.store.audit(res["case_id"])]
    assert events == ["opened", "awaiting_review", "decided"]
    assert inv2.store.get(res["case_id"])["decided_by"] == "amo"


class HallucinatingLLM(FakeLLM):
    """Cites a transfer the tools never returned."""

    def generate(self, messages, schema, *, role="", context=None) -> LLMResult:
        res = super().generate(messages, schema, role=role, context=context)
        if schema is SarReport:
            rep = res.parsed.model_copy(
                update={
                    "cited_edge_ids": [*res.parsed.cited_edge_ids, 987_654_321],
                    "recommended_action": "monitor",
                }
            )
            res.parsed = rep
        return res


def test_hallucinated_citations_are_dropped(tk):
    zone = GrayZone(low=0.0, high=0.0)
    inv = Investigator(tk, HallucinatingLLM(), zone=zone)
    res = inv.start(tk.ws.alerts(zone, band="all", limit=1)[0]["edge_id"])
    st = res["state"]
    assert 987_654_321 not in st["report"]["cited_edge_ids"]
    assert st["citations"]["hallucinated"] == 1
    assert st["final"]["action"] == "monitor"  # no block, so no human step


def test_investigator_tool_loop_respects_budget(tk):
    zone = GrayZone(low=0.0, high=0.0)
    inv = Investigator(tk, FakeLLM(), zone=zone, max_steps=1)
    res = inv.run(tk.ws.alerts(zone, band="all", limit=1)[0]["edge_id"], reviewer=lambda p: APPROVE)
    tools = [e["tool"] for e in res["state"]["evidence"]]
    assert tools[:2] == ["account_profile", "find_patterns"]
    assert len(tools) == 3  # two seeded calls + one agent step


def test_eval_agent_vs_model(ws, tk):
    zone = ws.gray_zone(low=ws.threshold / 4, high=0.9)
    gold = golden_set(ws, zone, n=16, test_frac=0.4, seed=1)
    assert len(gold) > 0 and set(gold["label"]) <= {0, 1}
    summary, df = evaluate(Investigator(tk, FakeLLM(), zone=zone), gold)
    assert summary["n_cases"] == len(gold) == len(df)
    for k in ("model", "agent"):
        assert 0 <= summary[k]["f1"] <= 1
    assert summary["hallucinated_citation_rate"] == 0
    assert "Agents" in report_markdown(summary)
