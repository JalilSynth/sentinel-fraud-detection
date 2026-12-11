# %% [markdown]
# # Sentinel: fairness and drift on Bank Account Fraud (Kaggle notebook, CPU)
#
# Settings: Accelerator = None (CPU, ~10 min per variant), Internet = on.
# Add the dataset **Bank Account Fraud Dataset Suite (NeurIPS 2022)**
# (`sgpjesus/bank-account-fraud-dataset-neurips-2022`).
#
# Protocol from the BAF paper: train LightGBM on months 0-5, test on months 6-7 at a 5% global
# false-positive rate, and compare false-positive rates across age groups (predictive
# equality). Month-over-month PSI shows which features drift.
#
# Output (download `/kaggle/working/artifacts/baf`): `<variant>/baf_metrics.json` and
# `<variant>/baf_feature_drift.csv` for each variant, plus `summary.md`.

# %%
# !pip install -q tabulate "git+https://github.com/JalilSynth/sentinel-fraud-detection.git"

# %%
from pathlib import Path

import pandas as pd

from sentinel.baf import run_baf
from sentinel.data.baf import load_baf

DATA = next(Path("/kaggle/input").rglob("Base.csv")).parent  # mount path varies on Kaggle
OUT = Path("/kaggle/working/artifacts/baf")
print("BAF data in", DATA, sorted(p.name for p in DATA.glob("*.csv")))

# %% Base variant, with and without the protected attribute
rows = {}
for variant in ["Base", "Variant I", "Variant II"]:
    if not (DATA / f"{variant}.csv").exists():
        continue
    for drop in (False, True):
        name = f"{variant}{' (age dropped)' if drop else ''}"
        r = run_baf(load_baf(DATA, variant), OUT / name, drop_protected=drop)
        rows[name] = {
            "PR-AUC": r["test"]["pr_auc"],
            "Recall at 5% FPR": r["test"]["recall_at_5pct_fpr"],
            "Predictive equality (FPR ratio by age)": r["predictive_equality_age"],
        }
        print(name, rows[name])

# %%
summary = pd.DataFrame(rows).T
print(summary.round(4).to_markdown())
(OUT / "summary.md").write_text(summary.round(4).to_markdown())
drift = pd.read_csv(OUT / "Base" / "baf_feature_drift.csv")
print(drift.head(10).to_markdown(index=False))
