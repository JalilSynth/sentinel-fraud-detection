# Sentinel 2.0: leak-free, cost-aware fraud and money-laundering detection

[![CI](https://github.com/JalilSynth/sentinel-fraud-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/JalilSynth/sentinel-fraud-detection/actions/workflows/ci.yml)

**[Try the live demo](https://sentinel-aml-agents.streamlit.app/)** on synthetic transfers: no login and no key. The default agent is a
rules baseline, not an LLM. If the app is asleep, wake it up and give it a minute.

Sentinel scores card transactions for fraud, explains every decision and picks the alert
threshold that minimises money lost, not a textbook metric. This repository is the rebuild of
Sentinel-X (v1, kept on the [`v1-legacy`](https://github.com/JalilSynth/sentinel-fraud-detection/tree/v1-legacy)
branch) and grows in phases toward a multi-agent fraud investigation system.

It is built in four phases, all on free tools: **1. a tabular core** for card fraud (below),
**2. graphs and real time** for money laundering on IBM AMLworld
([Phase 2](#phase-2-money-laundering-graphs-and-real-time-scoring)), **3. LLM agents** that
investigate the alerts the model is unsure about, with a human approving every block
([Phase 3](#phase-3-agents-that-investigate-gray-zone-alerts)), and **4. a public demo and
MLOps**: an analyst console, monitoring and a regression gate for the agents
([Phase 4](#phase-4-public-demo-and-mlops)).

![Sentinel analyst console: an agent-drafted SAR waiting for approval](docs/demo-case.png)

```mermaid
flowchart LR
    T[Transfers<br/>Redpanda] --> S[Streaming features<br/>Redis]
    S --> M[LightGBM + graph features<br/>PNA GNN challenger]
    M -->|confident| D[Auto close / alert]
    M -->|gray zone| A[LangGraph agents<br/>triage, investigator, writer]
    A <-->|tools| X[sentinel-mcp<br/>Neo4j, motifs, similar cases]
    A --> H[Analyst approves<br/>Streamlit console]
    A -.traces.-> L[Langfuse]
    M -.metrics.-> P[Prometheus + Grafana]
    A -.metrics.-> P
```

**Headline results on real data** (held-out test periods, free Kaggle hardware;
[details](#results)):

- **Card fraud (IEEE-CIS):** PR-AUC 0.560 vs 0.160 for a logistic baseline; the cost-optimal
  threshold catches 77.7% of fraud (81.4% of fraud dollars) and cuts fraud cost by 67.7%.
- **Money laundering (AMLworld, 5M transfers):** graph features lift F1 from 0.27 to 0.71 and
  precision from 0.30 to 0.92; a PNA graph neural network reaches PR-AUC 0.726 and catches
  88% of laundering at a 1% false-positive rate.
- **Fairness (BAF):** dropping the age column barely changes predictive equality (0.33 to
  0.43), evidence that proxies, not the column, drive the bias.

| | v1 (Sentinel-X) | v2 phase 1 |
| --- | --- | --- |
| Data | ULB credit card (PCA features, 2 days) | IEEE-CIS (590k real e-commerce transactions, 434 raw columns) + BAF for fairness |
| Split | Random 80/20 | Out-of-time train / valid / test with a label-delay gap |
| Leakage | Scaler fitted on all data | Every learned transform fitted on the training period only; tested |
| Behaviour | None | Velocity features per card and reconstructed client, identical offline and online |
| Model | Random Forest + SMOTE | LightGBM champion vs logistic baseline; TabPFN challenger on Kaggle GPU |
| Decision | 0.5 cut-off | Threshold that minimises review cost + fraud losses |
| Explanations | None | Per-transaction reason codes (TreeSHAP) and global drivers |
| Fairness and drift | None | Predictive equality across age groups (BAF protocol), PSI drift |
| Serving | Streamlit app that zeroed 25 of 28 inputs | FastAPI service with a streaming feature store |
| Quality | No tests | 16 tests, lint and an end-to-end smoke run in CI |

## How it works

```mermaid
flowchart LR
    A[Raw transactions] --> B[Entity keys<br/>card1, client_uid]
    B --> C[Velocity features<br/>past-only windows]
    C --> D[Row features]
    D --> E[Out-of-time split<br/>train | gap | valid | gap | test]
    E --> F[FeatureBuilder<br/>fit on train only]
    F --> G[LightGBM champion<br/>+ logistic baseline]
    G --> H[Cost-optimal threshold<br/>chosen on valid]
    H --> I[Test report, model card,<br/>SHAP drivers, drift]
    G --> J[FastAPI /v1/score]
    K[VelocityStore<br/>online history] --> J
```

Design choices worth calling out:

- **Accuracy is not a metric here.** With ~3.5% fraud, approving everything is 96.5% accurate.
  Sentinel reports PR-AUC, recall at a fixed 1% and 5% false-positive rate, and dollars saved.
- **No SMOTE.** Oversampling distorts probabilities, and the cost threshold needs honest
  probabilities. Imbalance is handled by the metric and the decision rule instead.
- **Time is respected everywhere.** Velocity features only look backwards, the split is by
  time with a gap for chargeback delay, and the threshold is tuned on a period the model did
  not train on, then reported once on the latest period.
- **Offline equals online.** The batch feature code is vectorised; the API uses a streaming
  store. A test asserts both produce the same numbers, so the model sees in production what it
  saw in training.

## Quickstart (no download, about two minutes)

```bash
git clone https://github.com/JalilSynth/sentinel-fraud-detection.git
cd sentinel-fraud-detection
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

sentinel synth --out data/synthetic                       # IEEE-CIS-shaped synthetic data
sentinel train --data-dir data/synthetic --out artifacts/ieee --gap-days 2 --dataset-name synthetic
cat artifacts/ieee/model_card.md
sentinel serve --artifacts artifacts/ieee                 # http://127.0.0.1:8000/docs
```

Synthetic data exercises the full pipeline; its scores are deliberately easy and say nothing
about real performance.

Score a transaction:

```bash
curl -s -X POST http://127.0.0.1:8000/v1/score -H 'Content-Type: application/json' -d '{
  "TransactionDT": 7900000, "TransactionAmt": 950.0, "ProductCD": "W",
  "card1": 1042, "addr1": 315, "D1": 120, "P_emaildomain": "protonmail.com",
  "DeviceType": "mobile"
}'
```

The response holds the fraud probability, the decision (`approve` or `review`), the five
features that pushed the score the most and the live velocity snapshot for that card.

## Real data

| Dataset | Use | Get it |
| --- | --- | --- |
| [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) | Champion model | `kaggle competitions download -c ieee-fraud-detection -p data/raw/ieee-cis` (accept the rules first) |
| [IBM AMLworld, NeurIPS 2023](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml) | Money-laundering graph (phase 2) | `kaggle datasets download -d ealtman2019/ibm-transactions-for-anti-money-laundering-aml -p data/raw/amlworld --unzip` |
| [Bank Account Fraud (BAF), NeurIPS 2022](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022) | Fairness and drift | `kaggle datasets download -d sgpjesus/bank-account-fraud-dataset-neurips-2022 -p data/raw/baf --unzip` |

```bash
sentinel train --data-dir data/raw/ieee-cis --out artifacts/ieee     # add --mlflow to track the run
sentinel train-baf --data-dir data/raw/baf --variant Base
```

No local GPU is needed. `notebooks/01_kaggle_train_ieee_cis.py` trains the champion in a free
Kaggle notebook, `notebooks/02_kaggle_tabpfn_challenger.py` pits the TabPFN tabular
foundation model against it on Kaggle's free GPU (add a free Prior Labs token as the Kaggle
secret `TABPFN_TOKEN` for the latest weights; see the top of the notebook), and
`notebooks/05_kaggle_baf_fairness_drift.py` runs the BAF fairness and drift study (with and without the age attribute). The notebooks find
the attached data under `/kaggle/input` themselves, since Kaggle's mount path changes.

## Results

All numbers below come from the free Kaggle notebooks in `notebooks/`, on held-out test
periods the models never saw during training or threshold tuning (December 2026 run).

### Card fraud: IEEE-CIS champion

Out-of-time test set: 88,581 transactions (3.48% fraud) after a 7-day label-delay gap.

| Model | PR-AUC | ROC-AUC | Recall at 1% FPR | Recall at 5% FPR |
| --- | --- | --- | --- | --- |
| Logistic baseline | 0.160 | | | |
| **LightGBM champion** | **0.560** | **0.907** | **0.485** | **0.664** |

At the cost-optimal threshold (picked on validation, applied once to test) the champion
catches **77.7% of fraudulent transactions and 81.4% of fraud dollars**, and cuts the total
cost of fraud (losses plus analyst reviews) by **67.7%** against approving everything.
PR-AUC is 3.5 times the logistic baseline, and 16 times the 0.035 a random ranking would score.

TabPFN challenger (`notebooks/02`): **pending.** The first Kaggle run stalled while
downloading the model weights, which now need a Prior Labs licence token. The notebook now
checks the weights first and fails within minutes with instructions, and falls back to the
openly licensed TabPFN-2 weights when no token is set.

### Money laundering: IBM AMLworld HI-Small

5.08M transfers, 60/20/20 out-of-time split, threshold chosen for best F1 on validation.
Metrics are for the laundering (minority) class.

| Model | PR-AUC | F1 | Precision | Recall at 1% FPR |
| --- | --- | --- | --- | --- |
| LightGBM, transfer features only | 0.18 | 0.27 | 0.30 | |
| LightGBM + 34 graph features | 0.701 | 0.709 | 0.92 | 0.814 |
| **PNA GNN** (PyTorch Geometric) | **0.726** | 0.697 | | **0.879** |

Graph context is what makes laundering visible: the same LightGBM goes from 0.27 to 0.71 F1
and from 30% to 92% precision once it sees how money flows around each account. Recall rises
in all 8 laundering typologies, for example fan-in 0.40 to 0.85 and gather-scatter 0.29 to
0.83. The GNN, which learns from the raw graph instead of hand-built features, matches that
F1 (0.697 vs 0.709), ranks better (PR-AUC 0.726, recall at 1% FPR 0.879) and has
higher recall than LightGBM + graph in all 8 typologies, most of all on cycles (0.62 to 0.87),
the pattern hand-built features capture worst. For reference, Egressy et al. (2024) report
about 0.68 minority F1 for the same architecture on HI-Medium.

### Fairness and drift: Bank Account Fraud (BAF)

LightGBM trained on months 0-5, tested on months 6-7 at a 5% global false-positive rate.
Predictive equality is the ratio of false-positive rates between age groups (1.0 means equal
treatment).

| Variant | PR-AUC | Recall at 5% FPR | Predictive equality (age) |
| --- | --- | --- | --- |
| Base | 0.193 | 0.550 | 0.33 |
| Base, age column dropped | 0.189 | 0.549 | 0.43 |
| Variant II | 0.214 | | 0.15 |

Dropping the protected attribute costs almost no accuracy (PR-AUC 0.193 to 0.189) yet barely
improves fairness (0.33 to 0.43): other features act as proxies for age, so "fairness through
unawareness" is not enough and a group-aware threshold or constraint is needed. The largest
month-over-month drift is in the velocity features (PSI 3.74 for `velocity_4w` and 1.89 for
`velocity_24h`, where above 0.25 is usually treated as major drift), which argues for
scheduled retraining and drift alerts in production.

## Phase 2: money-laundering graphs and real-time scoring

Card fraud can be scored row by row. Money laundering cannot: a single transfer of $9,000
looks normal until you see that the money came back to its sender four hops later. Phase 2
adds a graph layer on [IBM AMLworld](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml)
(NeurIPS 2023), the largest public labelled laundering dataset: 5M transfers between 515k
accounts in HI-Small, with every laundering attempt tagged by typology (fan-in, fan-out,
cycle, scatter-gather, gather-scatter, stack, bipartite, random).

![Scatter-gather laundering detected around one account (synthetic data)](docs/laundering-ring-synthetic.png)

```mermaid
flowchart LR
    A[AMLworld transfers] --> B[Leak-free graph features<br/>fan-in/out, pass-through, 2-cycles]
    B --> C[LightGBM<br/>edge-only vs + graph]
    A --> D[PNA GNN<br/>PyTorch Geometric, Kaggle GPU]
    C --> E[Model card<br/>F1, recall per typology]
    D --> E
    A --> F[(Neo4j<br/>investigation graph)]
    F --> G[Cycles, fan-in, money paths<br/>tools for the phase 3 agent]
    H[Redpanda topic<br/>transactions] --> I[Stream scorer]
    J[(Redis<br/>online graph features)] <--> I
    I --> K[Redpanda topic<br/>alerts + reason codes]
    A --> L[Motif miner + HTML graph<br/>why was this flagged?]
```

What is in it:

| Piece | What it does |
| --- | --- |
| `graph/amlworld.py` | Reads `*_Trans.csv` and `*_Patterns.txt`, labels every laundering transfer with its typology |
| `graph/features.py` | 34 graph features per transfer from past transfers only: windowed in/out counts and sums for sender and receiver, distinct counterparties, money arriving before it leaves (pass-through), repeat and reverse transfers. Vectorised (seconds on 5M rows) and identical in batch, in memory and in Redis (tested) |
| `graph/train.py` | LightGBM with edge features only vs with graph features, same out-of-time split as the AMLworld paper (60/20/20 by time), threshold for best F1 on validation, recall per typology |
| `graph/gnn.py` | PNA graph neural network (reverse message passing, edge updates, Egressy et al. 2024) classifying transfers, with a built-in vectorised neighbour sampler so it needs only `torch` and `torch_geometric` |
| `graph/patterns.py`, `graph/viz.py` | Finds the motif behind a flag (time-respecting cycles, fans, scatter-gather, gather-scatter) and draws it as a standalone HTML graph |
| `graph/neo4j_store.py` | Loads transfers into Neo4j (Bolt batches, `neo4j-admin` CSVs or an AuraDB Free sample) and exposes investigation queries |
| `stream/` | Redpanda bus, Redis feature store and a scorer that turns each transfer into a score, an alert and its reason codes |

### Try it without downloading anything

```bash
pip install -e ".[dev]"
sentinel aml-synth --out data/aml-synthetic          # AMLworld-shaped synthetic files
sentinel aml-train --data data/aml-synthetic/SYNTH_Trans.csv --out artifacts/aml-synthetic --dataset-name synthetic
sentinel aml-explain --data data/aml-synthetic/SYNTH_Trans.csv --out artifacts/aml-synthetic/ring.html
sentinel stream-demo --limit 5000                    # replay + score in one process
```

On the synthetic data the graph features lift test F1 from about 0.1 to about 0.87. The
synthetic data is deliberately easy, so these numbers only prove that the pipeline works.

### Real-time stack (Docker)

```bash
docker compose up -d                                  # Neo4j, Redpanda (+ console), Redis
pip install -e ".[stream,neo4j]"
sentinel stream-produce --data data/aml-synthetic/SYNTH_Trans.csv --rate 200
sentinel stream-score --artifacts artifacts/aml-synthetic --reset
sentinel neo4j-load --data data/aml-synthetic/SYNTH_Trans.csv   # then open http://localhost:7474
```

Example Cypher in Neo4j Browser (time-respecting cycles through an account):

```cypher
MATCH p = (a:Account {id: $account})-[:TRANSFER*2..6]->(a)
WHERE all(i IN range(0, size(relationships(p)) - 2)
          WHERE relationships(p)[i].ts <= relationships(p)[i + 1].ts)
RETURN p LIMIT 5
```

For all 5M HI-Small transfers, `neo4j-admin database import full` with the CSVs from
`sentinel.graph.neo4j_store.export_admin_csv` is much faster than Bolt. For the free cloud
tier (AuraDB Free: 200k nodes, 400k relationships) pass `--aura-sample`, which keeps every
laundering transfer and its neighbourhood.

### On real AMLworld data (free Kaggle notebooks)

| Notebook | Hardware | Output |
| --- | --- | --- |
| `notebooks/03_kaggle_aml_graph_baselines.py` | CPU, ~15 min | LightGBM edge-only vs graph model card, a laundering ring as HTML |
| `notebooks/04_kaggle_gnn_pna_amlworld.py` | GPU T4, ~1-2 h | PNA GNN metrics, per-transfer scores, comparison table with LightGBM |

Reference point from the literature: PNA with reverse message passing and edge updates
reaches about 0.68 minority-class F1 on HI-Medium, against 0.28 for a plain MLP (Egressy et
al., 2024). Our results on HI-Small are in [Results](#money-laundering-ibm-amlworld-hi-small).

## Phase 3: agents that investigate gray-zone alerts

The models score every transfer in milliseconds. Most alerts are clear, but some land in a
**gray zone** where the model is unsure. Only those reach a small team of LLM agents built
with LangGraph; they pull evidence through tools, write a report that cites transfer ids,
and **a human approves any account block**. The same tools are published as an MCP server, so
an analyst can investigate from any MCP client.

```mermaid
flowchart LR
    A[Alert + score<br/>+ reason codes] --> G{gate<br/>plain code}
    G -- below gray zone --> F[finalize<br/>case store + audit]
    G -- gray --> T[triage agent]
    G -- above --> C[collect evidence]
    T -- close --> F
    T -- investigate / escalate --> C
    C --> I[investigator agent]
    I -- tool call --> R[run_tool<br/>profile, motifs, neighbours,<br/>money path, similar cases]
    R --> I
    I -- finish --> S[summarize] --> W[report writer<br/>SAR draft, citation check]
    W -- close / monitor --> F
    W -- block + SAR --> H[human review<br/>interrupt]
    H --> F
```

Design choices worth calling out:

- **The LLM does not score transactions.** Classifiers stay the detection layer: a 2026
  study found a Llama 3.3 70B agent right 65% of the time on PaySim against 72% for XGBoost
  ([arXiv:2607.19266](https://arxiv.org/pdf/2607.19266)). Agents only work the alerts the
  model is unsure about, and code, not a prompt, decides which those are.
- **Structured outputs everywhere.** Triage, each investigator step, the conclusion and the
  report are Pydantic models. The client asks for JSON schema output, falls back to JSON mode,
  strips `<think>` blocks and allows one repair turn, so 8B local models work too.
- **No leakage into the agents.** Tools never return labels or typologies, see only
  transfers up to the alert time plus an investigation horizon (`--horizon-hours`, default
  24, `0` for strict real time), and `similar_cases` searches only cases confirmed at least a
  week before the alert. Tests check all three.
- **Citations are verified.** Any transfer id in the report that no tool returned is removed
  and counted as a hallucinated citation.
- **Human in the loop that survives restarts.** A block pauses the graph with LangGraph's
  `interrupt()`; state is checkpointed in SQLite per case, so the analyst can approve hours
  later from another process, the MCP server or the CLI. Every step lands in an audit table
  (who decided what, when, on which evidence).
- **$0 and provider-agnostic.** Ollama locally for development, Groq's free tier for the
  demo, Gemini (AI Studio) and OpenRouter free models as fallbacks, all through the
  OpenAI-compatible API with one small `httpx` client. A chain like `groq,gemini,openrouter`
  moves to the next provider on rate limits. A record/replay mode lets the public demo show
  real model answers without any key, and tests run offline with a deterministic fake model.
- **Observable.** With Langfuse configured, each case is one trace: graph nodes as spans,
  every LLM call as a generation with tokens and latency, every tool call as a tool span.

### Try it (no keys, no download)

```bash
pip install -e ".[agents]"
sentinel aml-synth --out data/aml-synthetic --n-accounts 1500 --days 10 --n-attempts 48
sentinel aml-train --data data/aml-synthetic/SYNTH_Trans.csv --out artifacts/aml-synthetic --dataset-name synthetic
sentinel agent-investigate --decision defer      # top gray-zone alert; pauses if it recommends a block
sentinel agent-cases                             # case list with status
sentinel agent-review <CASE_ID> --decision approve --analyst you
sentinel agent-eval --n-cases 200                # agent vs model, writes artifacts/agent-eval/
```

Without `--llm` (or `SENTINEL_LLM`) the agents run on `fake`, a transparent rules policy, so
everything works offline; its numbers are a rules baseline, not an LLM result.

### With a real model (free)

```bash
# Local: install Ollama, then
ollama pull qwen3:8b
sentinel agent-investigate --llm ollama

# Free cloud tiers (keys from console.groq.com, aistudio.google.com, openrouter.ai)
export GROQ_API_KEY=...  GEMINI_API_KEY=...  OPENROUTER_API_KEY=...
sentinel agent-eval --llm groq,gemini,openrouter --n-cases 200 --record artifacts/agent-eval/answers.jsonl
sentinel agent-investigate --llm replay:artifacts/agent-eval/answers.jsonl   # replay, no key
```

Models are set per provider with `SENTINEL_OLLAMA_MODEL`, `SENTINEL_GROQ_MODEL`,
`SENTINEL_GEMINI_MODEL` and `SENTINEL_OPENROUTER_MODEL` (defaults: `qwen3:8b`,
`openai/gpt-oss-120b`, `gemini-3.8-flash`, `openai/gpt-oss-120b:free`). See `.env.example`.

### sentinel-mcp

```bash
sentinel mcp-serve                                        # stdio, for desktop clients
sentinel mcp-serve --transport streamable-http --port 8765  # http://127.0.0.1:8765/mcp
```

Tools: `list_alerts`, `score_transaction`, `account_profile`, `find_patterns`,
`graph_neighbors`, `money_path`, `similar_cases`, `open_case`, `investigate_case`,
`review_case`, `get_case`, `list_cases`, plus an `investigate_alert` prompt. A client entry
looks like this (use the absolute path of the repository as `cwd`):

```json
{
  "mcpServers": {
    "sentinel": {
      "command": "sentinel",
      "args": ["mcp-serve", "--llm", "ollama"],
      "cwd": "/path/to/sentinel-fraud-detection"
    }
  }
}
```

Add `--neo4j` to `mcp-serve` or `agent-investigate` to answer neighbourhood and money-path
questions from the Neo4j graph of phase 2 instead of pandas.

### Tracing with Langfuse

`pip install -e ".[tracing]"`, then set `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and
`LANGFUSE_HOST` (the free Cloud Hobby plan, or a self-hosted Langfuse). Nothing else changes;
without the keys tracing is off.

### Evaluation: agent vs model

`sentinel agent-eval` builds a golden set from gray-zone transfers of the **test period
only** (up to half laundering), runs the whole graph on each case with the human step
auto-approved, and compares the agents' decision with the model threshold on the same cases:
accuracy, precision, recall, F1, cases the agents fixed and broke, escalation rate, typology
accuracy, hallucinated citations, and LLM calls, tokens and latency per case. The table for
real LLMs on AMLworld will be added after the first run with Ollama and Groq.

## Phase 4: public demo and MLOps

### Analyst console (Streamlit, free hosting)

`streamlit_app.py` is the whole stack in one page: transfers stream through the real-time
scorer, gray-zone alerts land in a case queue, the agents investigate on demand and you are
the analyst who approves or rejects a block. The laundering neighbourhood is drawn from what
the tools could see, and every decision lands in the audit trail.

```bash
pip install -e ".[agents,demo]"
streamlit run streamlit_app.py
```

It needs no download and no key: on first start it builds a synthetic AMLworld-shaped world
and trains the graph model on it (well under a minute). Agent models in the sidebar:

| Option | Needs | What you see |
| --- | --- | --- |
| Rules baseline | nothing | a transparent rules policy (not an LLM) |
| Replay | `demo/answers.jsonl` recorded with `--record` | real LLM answers, no key at view time |
| Groq / Gemini live | `GROQ_API_KEY` / `GEMINI_API_KEY` in the app secrets | free-tier LLMs, live |

The public instance runs at [sentinel-aml-agents.streamlit.app](https://sentinel-aml-agents.streamlit.app/).

**Deploy your own for free on Streamlit Community Cloud:** fork the repo, open
share.streamlit.io, choose this repository, branch `main` and file `streamlit_app.py`.
`requirements.txt` installs the package with its `agents` and `demo` extras. Add keys under
*Settings > Secrets* only if you want live LLMs (they are optional). Run it on real AMLworld
with `SENTINEL_DEMO_DATA` and `SENTINEL_DEMO_ARTIFACTS`.

![Live stream tab](docs/demo-stream.png)

### Monitoring: Prometheus and Grafana

```bash
docker compose --profile monitoring up -d          # Prometheus :9090, Grafana :3000
sentinel stream-score --artifacts artifacts/aml --metrics-port 9108
sentinel mcp-serve --metrics-port 9109              # agent metrics
```

The FastAPI service also serves `/metrics`. The provisioned dashboard shows throughput, alert
rate, scoring latency percentiles, agent cases by outcome, case time, LLM tokens by provider,
hallucinated citations and how many cases reached a human. Screenshot from a run with the
synthetic stream and the rules model:

![Grafana dashboard](docs/grafana-dashboard.png)

### Agents under test: LLM judge and a CI gate

`sentinel agent-eval --judge <model>` has a second model grade every SAR draft against its
case file (grounded, complete, actionable, 1 to 5); scores go into the report and to
Langfuse as session scores. Gate options make the evaluation fail the build on a regression:

```bash
sentinel agent-eval --llm groq --judge gemini --n-cases 200 \
    --min-agent-f1 0.6 --max-hallucination 0.02 --min-judge 3.5
```

CI runs the same gate offline on every pull request, with the rules model standing in for
the LLM, so a change that breaks routing, citations or the report pipeline fails the build.

### The 3-minute video

The shot list is in [docs/demo-video-script.md](docs/demo-video-script.md).

## Repository layout

```
src/sentinel/
  data/          IEEE-CIS and BAF loaders, synthetic generator
  graph/         AMLworld loader, graph features, LightGBM + PNA GNN, motifs, Neo4j, HTML graph
  stream/        Redpanda bus, Redis feature store, real-time scorer
  agents/        LangGraph investigation graph, tools, LLM providers, MCP server, evaluation, judge
  monitoring.py  Prometheus metrics
  demo.py        data for the public demo
  features/      entity keys, velocity (batch + streaming), FeatureBuilder
  models/        LightGBM champion, baseline, reason codes
  evaluation/    ranking metrics, cost model, fairness, drift (PSI)
  api/           FastAPI service
  split.py       out-of-time splits
  train.py       training pipeline and model card
  baf.py         fairness and drift study
  cli.py         `sentinel` command
notebooks/       Kaggle notebooks (champion, TabPFN, AML baselines, GNN, BAF fairness)
streamlit_app.py    public analyst console (Streamlit Community Cloud)
monitoring/         Prometheus config and the provisioned Grafana dashboard
docker-compose.yml  Neo4j, Redpanda, Redis (+ Ollama and Prometheus/Grafana profiles)
tests/           pytest suite, runs on synthetic data
```

## Roadmap

1. **Tabular core** (done): leak-free features, champion model, cost threshold,
   explanations, fairness and drift.
2. **Graph and streaming** (done): money-laundering graphs (IBM AMLworld) with a PNA
   GNN, Neo4j investigation graph, Redpanda and Redis for real-time scoring.
3. **Agents** (done): a LangGraph team (triage, investigator, report writer) on
   gray-zone alerts with human approval, local or free-tier LLMs, the `sentinel-mcp` server,
   Langfuse tracing and an agent-vs-model evaluation.
4. **Demo and MLOps** (this release): Streamlit analyst console with replay mode, Prometheus
   and Grafana, LLM-as-judge and an agent regression gate in CI.

Next: run the agent evaluation with Ollama and Groq on AMLworld, record replay answers for
the public demo, and record the video. Optional extras from the research plan: a "data
scientist" agent that proposes and tests features, and an LLM-driven fraud simulator.
