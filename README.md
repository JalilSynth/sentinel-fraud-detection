# Sentinel 2.0: leak-free, cost-aware fraud detection

[![CI](https://github.com/JalilSynth/sentinel-fraud-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/JalilSynth/sentinel-fraud-detection/actions/workflows/ci.yml)

Sentinel scores card transactions for fraud, explains every decision and picks the alert
threshold that minimises money lost, not a textbook metric. This repository is the rebuild of
Sentinel-X (v1, kept on the [`v1-legacy`](https://github.com/JalilSynth/sentinel-fraud-detection/tree/v1-legacy)
branch) and grows in phases toward a multi-agent fraud investigation system.

**Phase 1 (this release): the tabular core.**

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
| [Bank Account Fraud (BAF), NeurIPS 2022](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022) | Fairness and drift | `kaggle datasets download -d sgpjesus/bank-account-fraud-dataset-neurips-2022 -p data/raw/baf --unzip` |

```bash
sentinel train --data-dir data/raw/ieee-cis --out artifacts/ieee     # add --mlflow to track the run
sentinel train-baf --data-dir data/raw/baf --variant Base
```

No local GPU is needed. `notebooks/01_kaggle_train_ieee_cis.py` trains the champion in a free
Kaggle notebook, and `notebooks/02_kaggle_tabpfn_challenger.py` pits the TabPFN tabular
foundation model against it on Kaggle's free GPU.

## Results

Real-data results are published in the model card after the first full Kaggle run
(`artifacts/ieee/model_card.md`, `artifacts/baf/Base/baf_metrics.json`).

## Repository layout

```
src/sentinel/
  data/          IEEE-CIS and BAF loaders, synthetic generator
  features/      entity keys, velocity (batch + streaming), FeatureBuilder
  models/        LightGBM champion, baseline, reason codes
  evaluation/    ranking metrics, cost model, fairness, drift (PSI)
  api/           FastAPI service
  split.py       out-of-time splits
  train.py       training pipeline and model card
  baf.py         fairness and drift study
  cli.py         `sentinel` command
notebooks/       Kaggle notebooks (champion, TabPFN challenger)
tests/           pytest suite, runs on synthetic data
```

## Roadmap

1. **Tabular core** (this release): leak-free features, champion model, cost threshold,
   explanations, fairness and drift.
2. **Graph and streaming:** money-laundering graphs (IBM AMLworld) with a GNN, Redpanda and
   Redis for real-time scoring.
3. **Agents:** a LangGraph investigator that pulls evidence, explains a case and drafts the
   analyst report, running on local or free-tier LLMs, plus an MCP server exposing Sentinel's
   tools.
4. **Demo and MLOps:** public dashboard, monitoring and evaluation of the agents.
