# %% [markdown]
# # Sentinel 2.0: train the champion on IEEE-CIS (Kaggle notebook)
#
# Run on Kaggle (free CPU is enough for LightGBM; ~10 min). Add the
# **IEEE-CIS Fraud Detection** competition data to the notebook, then run all cells.
# Download `/kaggle/working/artifacts` afterwards and point `sentinel serve` at it.

# %%
# !pip install -q "git+https://github.com/JalilSynth/sentinel-fraud-detection.git"

# %%
from pathlib import Path

from sentinel.data.ieee_cis import load_ieee_cis
from sentinel.train import TrainConfig, train

# Kaggle's mount path for attached data changes over time, so find the folder instead of
# hard-coding /kaggle/input/ieee-fraud-detection.
DATA = next(Path("/kaggle/input").rglob("train_transaction.csv")).parent
print("IEEE-CIS data in", DATA)
df = load_ieee_cis(DATA)
print(df.shape, f"fraud rate {df['isFraud'].mean():.2%}")

# %%
metrics = train(df, "/kaggle/working/artifacts/ieee", TrainConfig(gap_days=7))
print(Path("/kaggle/working/artifacts/ieee/model_card.md").read_text())
