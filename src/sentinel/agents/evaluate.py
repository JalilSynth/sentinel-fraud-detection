"""Agent vs model on a golden set of gray-zone cases.

The question this answers is the honest one: *on the alerts the model is unsure about, does an
LLM investigation make better decisions than the model's threshold alone, and at what cost?*

* **Golden set.** Gray-zone transfers from the test period only (the last ``test_frac`` of
  time, the same split the model was evaluated on), stratified so that up to half are
  laundering. Labels are used for scoring, never shown to the agents.
* **Model baseline.** ``score >= threshold`` (the F1-optimal threshold from validation).
* **Agent.** The full graph; the human step is simulated by approving every recommendation,
  so the numbers measure the agents' recommendation, not an analyst's corrections.
* **Reported.** Accuracy, precision, recall, F1 for both; cases the agent fixed and cases it
  broke relative to the model; escalation rate; typology accuracy on laundering cases;
  hallucinated citations; LLM calls, tokens and latency per case.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sentinel.agents.graph import Investigator
from sentinel.agents.tools import GrayZone, Workspace


def golden_set(
    ws: Workspace, zone: GrayZone, n: int = 200, test_frac: float = 0.2, seed: int = 0
) -> pd.DataFrame:
    if ws.labels.empty:
        raise ValueError("golden set needs labelled data")
    ts = ws.by_id["ts"]
    cutoff = ts.quantile(1 - test_frac)
    s = ws.scores
    mask = (ts.reindex(s.index) >= cutoff) & (s >= zone.low) & (s < zone.high)
    ids = s.index[mask.to_numpy()]
    y = ws.labels.reindex(ids)
    rng = np.random.default_rng(seed)
    pos, neg = ids[y.to_numpy() == 1], ids[y.to_numpy() == 0]
    n_pos = min(len(pos), n // 2)
    n_neg = min(len(neg), n - n_pos)
    pick = np.concatenate(
        [rng.choice(pos, n_pos, replace=False), rng.choice(neg, n_neg, replace=False)]
    )
    rng.shuffle(pick)
    return pd.DataFrame(
        {
            "edge_id": pick.astype(int),
            "label": ws.labels.reindex(pick).to_numpy().astype(int),
            "pattern": ws.patterns.reindex(pick).fillna("NONE").to_numpy(),
            "score": s.reindex(pick).round(5).to_numpy(),
        }
    )


def _binary(y, p) -> dict:
    y, p = np.asarray(y, bool), np.asarray(p, bool)
    tp, fp, fn = int((y & p).sum()), int((~y & p).sum()), int((y & ~p).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {
        "accuracy": round(float((y == p).mean()), 4) if len(y) else 0.0,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "flagged": int(p.sum()),
    }


def evaluate(inv: Investigator, golden: pd.DataFrame, progress=None) -> tuple[dict, pd.DataFrame]:
    rows = []
    thr = inv.tk.ws.threshold
    for i, g in enumerate(golden.itertuples(index=False)):
        t0 = time.perf_counter()
        res = inv.run(int(g.edge_id), reviewer=lambda p: {"decision": "approve", "analyst": "eval"})
        st = res["state"]
        f = st["final"]
        rows.append(
            {
                "edge_id": int(g.edge_id),
                "label": int(g.label),
                "pattern": g.pattern,
                "score": float(g.score),
                "model_flag": bool(g.score >= thr),
                "agent_flag": bool(f["suspicious"]),
                "triage": (st.get("triage") or {}).get("action"),
                "recommendation": f["agent_recommendation"],
                "escalated": st.get("review") is not None,
                "typology": (st.get("report") or {}).get("typology"),
                "cited": (st.get("citations") or {}).get("cited", 0),
                "hallucinated": (st.get("citations") or {}).get("hallucinated", 0),
                "llm_calls": f["llm_calls"],
                "tokens": f["prompt_tokens"] + f["completion_tokens"],
                "llm_latency_ms": f["llm_latency_ms"],
                "case_ms": round((time.perf_counter() - t0) * 1_000, 1),
                "errors": len(st.get("errors", [])),
            }
        )
        if progress:
            progress(i + 1, len(golden), rows[-1])
    df = pd.DataFrame(rows)
    y = df["label"].to_numpy()
    model_ok = df["model_flag"].to_numpy() == y
    agent_ok = df["agent_flag"].to_numpy() == y
    pos = df[df["label"] == 1]
    summary = {
        "llm": inv.llm.name,
        "n_cases": len(df),
        "n_laundering": int(y.sum()),
        "gray_zone": {"low": inv.zone.low, "high": inv.zone.high},
        "model_threshold": thr,
        "model": _binary(y, df["model_flag"]),
        "agent": _binary(y, df["agent_flag"]),
        "agent_fixed_model": int((agent_ok & ~model_ok).sum()),
        "agent_broke_model": int((~agent_ok & model_ok).sum()),
        "escalation_rate": round(float(df["escalated"].mean()), 4),
        "triage_close_rate": round(float((df["triage"] == "close").mean()), 4),
        "typology_accuracy": round(float((pos["typology"] == pos["pattern"]).mean()), 4)
        if len(pos)
        else None,
        "hallucinated_citation_rate": round(
            float(df["hallucinated"].sum() / max(df["cited"].sum(), 1)), 4
        ),
        "mean_llm_calls": round(float(df["llm_calls"].mean()), 2),
        "mean_tokens": round(float(df["tokens"].mean()), 1),
        "p50_case_ms": round(float(df["case_ms"].median()), 1),
        "p95_case_ms": round(float(df["case_ms"].quantile(0.95)), 1),
        "cases_with_llm_errors": int((df["errors"] > 0).sum()),
    }
    return summary, df


def report_markdown(s: dict) -> str:
    def row(name, m):
        cells = [f"{m[k]:.3f}" for k in ("accuracy", "precision", "recall", "f1")]
        return f"| {name} | {' | '.join(cells)} | {m['flagged']} |"

    lines = [
        f"# Agent vs model on {s['n_cases']} gray-zone cases ({s['n_laundering']} laundering)",
        "",
        f"LLM: `{s['llm']}`. Gray zone: scores in [{s['gray_zone']['low']:.4f}, "
        f"{s['gray_zone']['high']:.4f}); model threshold {s['model_threshold']:.4f}.",
        "",
        "| Decision maker | Accuracy | Precision | Recall | F1 | Flagged |",
        "| --- | --- | --- | --- | --- | --- |",
        row("Model threshold", s["model"]),
        row("Agents (triage + investigator + writer)", s["agent"]),
        "",
        f"* Agent fixed {s['agent_fixed_model']} model mistakes and broke {s['agent_broke_model']} "
        "correct model decisions.",
        f"* Escalated to a human: {s['escalation_rate']:.1%}; closed at triage: "
        f"{s['triage_close_rate']:.1%}.",
        f"* Typology named correctly on laundering cases: {s['typology_accuracy']}",
        f"* Hallucinated citations: {s['hallucinated_citation_rate']:.1%} of cited transfer ids.",
        f"* Cost per case: {s['mean_llm_calls']} LLM calls, {s['mean_tokens']:.0f} tokens, "
        f"p50 {s['p50_case_ms']:.0f} ms, p95 {s['p95_case_ms']:.0f} ms.",
    ]
    return "\n".join(lines) + "\n"


def write_eval(out_dir: str | Path, summary: dict, cases: pd.DataFrame) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "agent_eval.json").write_text(json.dumps(summary, indent=2, default=float))
    (out / "agent_eval.md").write_text(report_markdown(summary))
    cases.to_csv(out / "agent_eval_cases.csv", index=False)
    return out
