# Sentinel: 3-minute demo video

Goal: show a recruiter or hiring manager, in three minutes, that Sentinel is a full fraud
platform with honest metrics, not a notebook. Record in English, 1080p, browser at 110% zoom.
Free tools: OBS Studio to record, DaVinci Resolve or Clipchamp to cut.

**Before recording:** `docker compose up -d` and `docker compose --profile monitoring up -d`,
Ollama running with `qwen3:8b` (or a Groq key), Langfuse keys set, the Streamlit app open,
Grafana open on the Sentinel dashboard, the README Results section open in a tab.

| Time | Screen | Say (roughly) |
| --- | --- | --- |
| 0:00-0:15 | README top: diagram | "Sentinel detects card fraud and money laundering. Fast models score every transfer; LLM agents investigate only the hard cases; a human approves every block. Everything runs on free tools." |
| 0:15-0:45 | Streamlit, Live stream tab, turn Stream on | "Transfers replay through the same streaming features and graph model as production, about 10 ms each. Most are clear. The ones in the gray zone, where the model is unsure, go to the case queue." |
| 0:45-1:30 | Case queue: pick an alert, Investigate with agents; open tool calls and the graph | "The triage agent decides it is worth a look. The investigator calls tools: the account profile, a laundering motif miner, similar past cases. Here it found a scatter-gather pattern through six mule accounts. The writer drafts a SAR, and every transfer it cites is checked against what the tools returned." |
| 1:30-1:50 | Click Approve; show the audit trail | "Blocking an account needs a person. The graph pauses until I approve, and the audit trail records who decided what." |
| 1:50-2:15 | Langfuse trace of the same case | "Each case is one trace: every node, LLM call, token count and latency. Here the whole case cost N tokens on a free model." |
| 2:15-2:35 | Grafana dashboard | "Prometheus and Grafana track throughput, latency, cases by outcome and hallucinated citations." |
| 2:35-3:00 | README Results, then the agent eval table | "On real data: PR-AUC 0.56 on IEEE-CIS, graph features lift AML F1 from 0.27 to 0.71, the GNN reaches 0.73 PR-AUC, and the agents are measured against the model on the same cases, with an LLM judge and a CI gate. Link in the description." |

Tips: keep the mouse still while talking; cut every pause longer than a second; add
captions (most people watch muted); end on the GitHub URL and the live demo URL.
