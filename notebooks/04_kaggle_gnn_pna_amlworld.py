# %% [markdown]
# # Sentinel phase 2: PNA graph neural network on AMLworld (Kaggle notebook, free GPU)
#
# Settings: Accelerator = GPU T4 x2 (or P100), Internet = on.
# Add the dataset **IBM Transactions for Anti Money Laundering (AML)**
# (`ealtman2019/ibm-transactions-for-anti-money-laundering-aml`).
#
# The model classifies every transfer using multi-hop structure: PNA message passing with edge
# features, reverse message passing and edge updates (Egressy et al., AAAI 2024). Mini-batches
# come from Sentinel's own neighbour sampler, so only `torch_geometric` (pure Python) is needed.
# Expect roughly 5 to 10 minutes per epoch on HI-Small with a T4.
#
# Output in `/kaggle/working/artifacts/aml`: `gnn_metrics.json`, `gnn.pt`, `gnn_scores.csv`
# (scores for every valid/test transfer, usable by `sentinel aml-explain --scores` and
# `sentinel neo4j-load --scores`).

# %%
# !pip install -q torch_geometric tabulate "git+https://github.com/JalilSynth/sentinel-fraud-detection.git"

# %%
import json
from pathlib import Path

import pandas as pd
import torch

from sentinel.graph.amlworld import load_amlworld
from sentinel.graph.gnn import GnnConfig, train_gnn

print(torch.__version__, "CUDA:", torch.cuda.is_available())
FILE = "HI-Small"
trans = next(Path("/kaggle/input").rglob(f"{FILE}_Trans.csv"))
edges = load_amlworld(trans, trans.with_name(f"{FILE}_Patterns.txt"))
OUT = Path("/kaggle/working/artifacts/aml")

# %%
cfg = GnnConfig(epochs=12, patience=3, batch_size=4_096, fanout=(30, 15), hidden=64)
gnn = train_gnn(edges, OUT, cfg)

# %% [markdown]
# ## GNN vs LightGBM on the same out-of-time test period
# Runs the LightGBM baselines too if notebook 03's output is not attached (adds ~15 min CPU).

# %%
lgbm_path = OUT / "metrics.json"
if not lgbm_path.exists():
    from sentinel.graph.train import AmlConfig, train_aml

    train_aml(edges, OUT, AmlConfig(dataset_name=f"AMLworld {FILE}"))
lgbm = json.loads(lgbm_path.read_text())

cols = ["f1", "precision", "recall", "pr_auc", "recall_at_1pct_fpr"]
table = pd.DataFrame(
    {
        "LightGBM, edge features": {k: lgbm["models"]["edge_only"]["test"][k] for k in cols},
        "LightGBM, + graph features": {k: lgbm["models"]["graph"]["test"][k] for k in cols},
        "PNA GNN": {k: gnn["test"][k] for k in cols},
    }
).T
print(table.round(4).to_markdown())
recall = pd.DataFrame(
    {
        "LightGBM + graph": lgbm["models"]["graph"]["test_recall_by_pattern"],
        "PNA GNN": gnn["test_recall_by_pattern"],
    }
)
print(recall.round(3).to_markdown())
report = table.round(4).to_markdown() + "\n\n" + recall.round(3).to_markdown()
(OUT / "comparison.md").write_text(report)
