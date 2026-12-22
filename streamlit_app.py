"""Sentinel analyst console: the public demo (Streamlit Community Cloud, $0).

    pip install -e ".[agents,demo]"
    streamlit run streamlit_app.py

Works with no download and no key: it builds a synthetic AMLworld-shaped world, trains the
graph model on it, streams transfers through the real-time scorer and lets the agent team
investigate gray-zone alerts, with you as the analyst who approves or rejects blocks. Add
``GROQ_API_KEY`` (or ``GEMINI_API_KEY``) to the app's secrets to run live free-tier LLMs, or
ship ``demo/answers.jsonl`` (recorded with ``sentinel agent-eval --record``) for replay mode.
"""

from __future__ import annotations

import json
import os
import time

# Free hosts report many cores but only grant a share of them. Without a cap, LightGBM starts one
# thread per reported core and training slows to a crawl. Set before anything loads OpenMP.
os.environ.setdefault("OMP_NUM_THREADS", "2")

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

st.set_page_config(
    page_title="Sentinel: AML investigation console", page_icon=":mag:", layout="wide"
)

# Streamlit secrets -> environment (the LLM factory reads env vars)
try:
    for _k in (
        "GROQ_API_KEY",
        "GEMINI_API_KEY",
        "OPENROUTER_API_KEY",
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_HOST",
    ):
        if _k in st.secrets and not os.getenv(_k):
            os.environ[_k] = str(st.secrets[_k])
except Exception:  # no secrets file locally
    pass

from sentinel.agents.cases import CaseStore  # noqa: E402
from sentinel.agents.graph import Investigator  # noqa: E402
from sentinel.agents.llm import llm_from_env  # noqa: E402
from sentinel.agents.tools import Toolkit, Workspace  # noqa: E402
from sentinel.demo import available_llms, ensure_demo_data, real_results  # noqa: E402
from sentinel.graph.features import GraphFeatureStore, iter_transactions  # noqa: E402
from sentinel.graph.patterns import explain_account  # noqa: E402
from sentinel.graph.viz import render_subgraph  # noqa: E402
from sentinel.stream.scorer import AmlModel, StreamScorer  # noqa: E402

REPLAY = "demo/answers.jsonl"
WARM_FRACTION = 0.7


@st.cache_resource(show_spinner="Building the synthetic world and training the graph model...")
def load_world():
    data, art = ensure_demo_data()
    ws = Workspace.from_csv(data, art)
    return ws, Toolkit(ws), str(art)


ws, tk, ART = load_world()
zone = ws.gray_zone()


def investigator(spec: str) -> Investigator:
    key = f"inv::{spec}"
    if key not in st.session_state:
        st.session_state[key] = Investigator(
            tk,
            llm_from_env(spec),
            store=st.session_state.setdefault("store", CaseStore()),
            zone=zone,
        )
    return st.session_state[key]


# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("Sentinel")
    st.caption("Fraud and money-laundering detection with agents that investigate the hard cases.")
    llms = available_llms(REPLAY)
    llm_label = st.selectbox(
        "Agent model",
        list(llms),
        help="Free options only. Live LLMs appear when an API key is set in the app secrets.",
    )
    llm_spec = llms[llm_label]
    analyst = st.text_input("Analyst name (audit trail)", value="demo-analyst")
    st.divider()
    st.markdown(
        f"**Model threshold** `{ws.threshold:.4f}`  \n"
        f"**Gray zone** `[{zone.low:.4f}, {zone.high:.4f})`  \n"
        f"**Transfers** `{len(ws.edges):,}`"
    )
    if llm_spec == "fake":
        st.info(
            "Rules baseline: a transparent policy standing in for the LLM so the demo runs "
            "offline. Its decisions are not an LLM's.",
            icon="ℹ️",
        )
    st.markdown("[GitHub repository](https://github.com/JalilSynth/sentinel-fraud-detection)")

tab_stream, tab_cases, tab_results, tab_about = st.tabs(
    ["Live stream", "Case queue", "Results", "How it works"]
)

# --------------------------------------------------------------------------- live stream
with tab_stream:
    st.subheader("Real-time scoring")
    st.caption(
        "Transfers replay in time order through the same streaming feature store and "
        "LightGBM graph model as production. Only gray-zone alerts go to the agents."
    )
    if "scorer" not in st.session_state:
        txs = list(iter_transactions(ws.edges))
        store = GraphFeatureStore()
        warm = int(len(txs) * WARM_FRACTION)
        for tx in txs[:warm]:
            store.update(tx)
        st.session_state.scorer = StreamScorer(AmlModel(ART), store)
        st.session_state.pending_tx = txs[warm:]
        st.session_state.feed = []
        st.session_state.queue = []

    c1, c2 = st.columns([1, 3])
    playing = c1.toggle("Stream", value=False)
    batch = c2.slider("Transfers per tick", 5, 100, 25)

    @st.fragment(run_every=1.0 if playing else None)
    def stream_panel():
        sc: StreamScorer = st.session_state.scorer
        if playing and st.session_state.pending_tx:
            for tx in st.session_state.pending_tx[:batch]:
                r = sc.process(tx)
                band = zone.band(r["score"])
                r["band"] = band
                st.session_state.feed.append(r)
                if band == "gray":
                    st.session_state.queue.append(r["edge_id"])
            st.session_state.pending_tx = st.session_state.pending_tx[batch:]
        s = sc.summary()
        feed = st.session_state.feed
        m = st.columns(4)
        m[0].metric("Scored", f"{s['scored']:,}")
        m[1].metric("Model alerts", f"{s['alerts']:,}")
        m[2].metric("Gray zone (to agents)", f"{len(st.session_state.queue):,}")
        m[3].metric("Mean latency", f"{s['mean_latency_ms']:.1f} ms")
        if feed:
            df = pd.DataFrame(feed[-15:][::-1])[
                ["edge_id", "src", "dst", "amount_usd", "score", "decision", "band", "latency_ms"]
            ]
            st.dataframe(df, hide_index=True, width="stretch")
        else:
            st.write("Turn on **Stream** to start scoring.")
        if not st.session_state.pending_tx:
            st.success("Replay finished.")

    stream_panel()

# --------------------------------------------------------------------------- case queue
with tab_cases:
    st.subheader("Gray-zone case queue")
    queue = list(dict.fromkeys(st.session_state.get("queue", [])))
    if not queue:
        queue = [a["edge_id"] for a in ws.alerts(zone, "gray", limit=40)]
        st.caption("No streamed alerts yet: showing the top gray-zone transfers.")
    options = {
        f"#{e}  score {ws.scores.loc[e]:.3f}  ${ws.by_id.loc[e, 'amount_usd']:,.0f}": e
        for e in queue[:200]
    }
    pick = st.selectbox("Alert", list(options))
    edge_id = options[pick]
    case = ws.case(edge_id)
    a, b = st.columns([2, 3])
    with a:
        st.markdown(
            f"**{case['src']} → {case['dst']}**, ${case['amount_usd']:,.2f} "
            f"({case['payment_format']}, {case['pay_currency']})"
        )
        st.markdown(
            f"Score **{case['score']:.4f}** vs threshold {case['threshold']:.4f} "
            f"→ model says **{case['model_decision']}**"
        )
        st.dataframe(pd.DataFrame(case["reasons"]), hide_index=True, width="stretch")
    with b:
        st.caption("Graph context of the transfer (what the sender and receiver did before)")
        st.json(case["context"], expanded=True)

    inv = investigator(llm_spec)
    results = st.session_state.setdefault("results", {})
    if st.button("Investigate with agents", type="primary"):
        with st.spinner(f"Agents working ({inv.llm.name})..."):
            t0 = time.perf_counter()
            res = inv.start(edge_id)
            res["seconds"] = time.perf_counter() - t0
        results[edge_id] = res

    res = results.get(edge_id)
    if res:
        stt = res["state"]
        st.divider()
        t = stt.get("triage") or {}
        st.markdown(
            f"**Route:** {stt.get('band')} zone · **Triage ({t.get('by', '-')})**: "
            f"{t.get('action', '-')} · {t.get('rationale', '')}"
        )
        with st.expander(f"Investigator tool calls ({len(stt.get('evidence', []))})"):
            for e in stt.get("evidence", []):
                st.markdown(f"`{e['tool']}({json.dumps(e['args'])})` · {e.get('ms', 0):.0f} ms")
                st.json(e["output"], expanded=False)
        if stt.get("report"):
            r = stt["report"]
            st.markdown(f"### {r['title']}")
            st.markdown(
                f"**Typology:** {r['typology']} · **Recommendation:** "
                f"`{r['recommended_action']}` · confidence {r['confidence']:.0%}"
            )
            st.write(r["narrative"])
            cit = stt.get("citations") or {}
            st.caption(
                f"Cited transfers: {r['cited_edge_ids'][:30]} · "
                f"{cit.get('hallucinated', 0)} hallucinated citation(s) removed"
            )
        # the laundering neighbourhood, drawn from what the tools could see
        vis = ws.edges[ws.edges["ts"] <= stt["as_of"]]
        ex = explain_account(vis, case["src"], around_ts=case["ts"], days=14)
        if len(ex["subgraph"]):
            sub = ex["subgraph"]
            scores = pd.Series(ws.scores.reindex(sub["edge_id"]).to_numpy(), index=sub.index)
            html = render_subgraph(
                sub,
                case["src"],
                ex["findings"],
                scores=scores,
                title=f"Money flows around {case['src']}",
            )
            with st.expander("Graph around the sender", expanded=bool(ex["findings"])):
                st.iframe(html, height=760)  # SVG built by viz.py, values escaped
        if res["status"] == "pending_review":
            st.warning(
                "The agents recommend blocking the accounts and filing a SAR. A human must decide."
            )
            note = st.text_input("Note for the audit trail", key=f"note{edge_id}")
            c1, c2 = st.columns(2)
            for col, label, decision in (
                (c1, "Approve block + SAR", "approve"),
                (c2, "Reject (monitor instead)", "reject"),
            ):
                if col.button(label, key=f"{decision}{edge_id}"):
                    results[edge_id] = inv.resume(
                        res["case_id"], {"decision": decision, "analyst": analyst, "note": note}
                    )
                    st.rerun()
        f = stt.get("final")
        if f:
            st.success(
                f"Final: **{f['action']}** by {f['decided_by']} · {f['llm_calls']} LLM "
                f"calls · {f['prompt_tokens'] + f['completion_tokens']:,} tokens · "
                f"{f['tool_calls']} tool calls"
            )
            with st.expander("Audit trail"):
                st.dataframe(
                    pd.DataFrame(inv.store.audit(res["case_id"])), hide_index=True, width="stretch"
                )
            label = ws.labels.get(edge_id)
            if label is not None:
                st.caption(
                    f"Ground truth (hidden from the agents): "
                    f"{'laundering' if label else 'legitimate'}"
                )

# --------------------------------------------------------------------------- results
with tab_results:
    st.subheader("Results on real data")
    rr = real_results()
    if rr:
        st.caption(rr["source"])
        st.markdown("**Card fraud, IEEE-CIS** (out-of-time test, 3.48% fraud)")
        st.dataframe(pd.DataFrame(rr["ieee_cis"]["models"]), hide_index=True)
        ct = rr["ieee_cis"]["cost_threshold"]
        st.markdown(
            f"At the cost-optimal threshold: {ct['fraud_caught']:.1%} of fraud caught, "
            f"{ct['fraud_dollars_caught']:.1%} of fraud dollars, fraud cost cut "
            f"{ct['fraud_cost_cut']:.1%}."
        )
        st.markdown("**Money laundering, IBM AMLworld HI-Small** (5M transfers, minority class)")
        st.dataframe(pd.DataFrame(rr["amlworld_hi_small"]["models"]), hide_index=True)
        st.markdown("**Fairness, Bank Account Fraud** (predictive equality by age, 1.0 = equal)")
        st.dataframe(pd.DataFrame(rr["baf"]["models"]), hide_index=True)
    st.subheader("Agents vs model on this demo's gray zone")
    n = st.slider("Cases", 10, 60, 20, step=10)
    if st.button("Run evaluation"):
        from sentinel.agents.evaluate import evaluate, golden_set, report_markdown

        ev_inv = Investigator(tk, llm_from_env(llm_spec), zone=zone)
        gold = golden_set(ws, zone, n=n, seed=0)
        bar = st.progress(0.0)
        summary, _ = evaluate(
            ev_inv, gold, lambda i, k, _r: bar.progress(i / k), judge=llm_from_env(llm_spec)
        )
        st.markdown(report_markdown(summary))

# --------------------------------------------------------------------------- about
with tab_about:
    st.markdown(
        """
### How Sentinel works
1. **Detection (milliseconds).** Every transfer gets leak-free graph features from a streaming
   store (Redis in production) and a LightGBM score; a PNA graph neural network is the
   challenger. Thresholds come from validation data, never from the test set.
2. **Routing (code, not prompts).** Scores the model is sure about are closed or escalated
   automatically. Only the gray zone goes to the agents.
3. **Investigation (LangGraph).** A triage agent, an investigator that calls tools (account
   profile, laundering motif miner, neighbours, money paths, similar past cases) and a writer
   that drafts a SAR. Cited transfer ids are verified; invented ones are removed.
4. **Human in the loop.** Any block pauses the graph (`interrupt()`) until an analyst decides;
   every step is in the audit trail.
5. **Everything is measured.** Agents vs model on a golden set, an LLM judge for report
   quality, Langfuse traces, Prometheus metrics. All tools are also served over MCP.

Everything runs on free tiers: Kaggle GPUs for training, Ollama or Groq/Gemini free tiers for
the agents, Streamlit Community Cloud for this page.
"""
    )
