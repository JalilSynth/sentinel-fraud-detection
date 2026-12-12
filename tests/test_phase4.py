"""Phase 4: LLM judge, CI gate, Prometheus metrics and the Streamlit demo."""

from pathlib import Path

import pytest

pytest.importorskip("langgraph")

from sentinel import monitoring  # noqa: E402
from sentinel.agents.evaluate import check_gate, evaluate, golden_set  # noqa: E402
from sentinel.agents.fake import FakeLLM  # noqa: E402
from sentinel.agents.graph import Investigator  # noqa: E402
from sentinel.agents.judge import judge_case  # noqa: E402
from sentinel.agents.tools import GrayZone, Toolkit, Workspace  # noqa: E402


@pytest.fixture(scope="module")
def tk(aml, aml_artifacts):
    return Toolkit(Workspace(aml[0], aml_artifacts[0]))


def test_judge_grades_reports_and_flags_bad_citations(tk):
    zone = GrayZone(0.0, 0.0)
    inv = Investigator(tk, FakeLLM(), zone=zone)
    res = inv.run(
        tk.ws.alerts(zone, "all", 1)[0]["edge_id"], reviewer=lambda p: {"decision": "approve"}
    )
    st = res["state"]
    good = judge_case(FakeLLM(), st)
    assert good and 1 <= good["overall"] <= 5 and good["judge"] == "fake:rules"
    bad = dict(st, citations={"cited": 3, "valid": 1, "hallucinated": 2})
    worse = judge_case(FakeLLM(), bad)
    assert worse["grounded"] < good["grounded"] and worse["issues"]
    assert judge_case(FakeLLM(), {**st, "report": None}) is None


def test_eval_with_judge_and_gate(tk):
    ws = tk.ws
    zone = ws.gray_zone(low=ws.threshold / 4, high=0.9)
    gold = golden_set(ws, zone, n=12, test_frac=0.4, seed=2)
    summary, df = evaluate(Investigator(tk, FakeLLM(), zone=zone), gold, judge=FakeLLM())
    assert "judge" in summary and df["judge_overall"].notna().any()
    assert check_gate(summary, min_agent_f1=0.0, max_hallucination=0.0, min_judge=1.0) == []
    fails = check_gate(summary, min_agent_f1=1.01, min_judge=5.1)
    assert len(fails) == 2


def test_prometheus_metrics_are_recorded(tk):
    prom = pytest.importorskip("prometheus_client")
    before = (
        prom.REGISTRY.get_sample_value(
            "sentinel_agent_llm_calls_total", {"role": "triage", "provider": "fake"}
        )
        or 0
    )
    inv = Investigator(tk, FakeLLM(), zone=GrayZone(0.0, 1.0))
    inv.start(tk.ws.alerts(GrayZone(0.0, 1.0), "gray", 1)[0]["edge_id"])
    after = prom.REGISTRY.get_sample_value(
        "sentinel_agent_llm_calls_total", {"role": "triage", "provider": "fake"}
    )
    assert after == before + 1
    monitoring.record_score(0.3, "alert", 0.004)
    assert (
        prom.REGISTRY.get_sample_value("sentinel_transfers_scored_total", {"decision": "alert"})
        >= 1
    )


def test_streamlit_demo_runs_end_to_end(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("SENTINEL_DEMO_DIR", str(tmp_path / "demo"))
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    app = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    at = AppTest.from_file(str(app), default_timeout=300)
    at.run()
    assert not at.exception
    next(b for b in at.button if b.label == "Investigate with agents").click().run()
    assert not at.exception
    assert any("Route:" in m.value for m in at.markdown)
