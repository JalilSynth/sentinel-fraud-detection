# %% [markdown]
# # Sentinel phase 2: does graph context catch money laundering? (Kaggle notebook, CPU)
#
# Settings: Accelerator = None (CPU is enough, ~15 min), Internet = on.
# Add the dataset **IBM Transactions for Anti Money Laundering (AML)**
# (`ealtman2019/ibm-transactions-for-anti-money-laundering-aml`) to the notebook.
#
# Output (download `/kaggle/working/artifacts` when it finishes):
# - `aml/model_card.md`, `aml/metrics.json`: LightGBM with edge features only vs with
#   leak-free graph features, minority-class F1 and recall per laundering typology
# - `aml/ring.html`: a laundering cycle found around a flagged account, as an interactive graph

# %%
# !pip install -q "git+https://github.com/JalilSynth/sentinel-fraud-detection.git"

# %%
from pathlib import Path

from sentinel.graph.amlworld import load_amlworld
from sentinel.graph.patterns import explain_account
from sentinel.graph.train import AmlConfig, train_aml
from sentinel.graph.viz import write_subgraph_html

FILE = "HI-Small"  # also works with LI-Small, HI-Medium (needs ~30 GB RAM)
trans = next(Path("/kaggle/input").rglob(f"{FILE}_Trans.csv"))
edges = load_amlworld(trans, trans.with_name(f"{FILE}_Patterns.txt"))
print(f"{len(edges):,} transfers, laundering rate {edges['is_laundering'].mean():.3%}")
print(edges["pattern"].value_counts())

# %%
OUT = Path("/kaggle/working/artifacts/aml")
metrics = train_aml(edges, OUT, AmlConfig(dataset_name=f"AMLworld {FILE}"))
print((OUT / "model_card.md").read_text())

# %% [markdown]
# ## A laundering ring, explained
# Pick a cycle from the test period, mine motifs around its first account and render them.

# %%
import pandas as pd  # noqa: E402

t_test = edges["ts"].quantile(0.8)
cycle = edges[(edges["pattern"] == "CYCLE") & (edges["ts"] >= t_test)].iloc[0]
res = explain_account(edges, str(cycle["src"]), around_ts=int(cycle["ts"]))
for f in res["findings"]:
    print(f["pattern"], "|", f["detail"], "|", f"${f['total_usd']:,.0f}")
write_subgraph_html(OUT / "ring.html", res["subgraph"], str(cycle["src"]), res["findings"])
pd.DataFrame(res["findings"]).to_json(OUT / "ring_findings.json", orient="records", indent=2)
