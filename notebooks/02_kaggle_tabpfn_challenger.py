# %% [markdown]
# # TabPFN challenger vs LightGBM champion (Kaggle GPU notebook)
#
# TabPFN is a tabular foundation model (Prior Labs) that predicts in a single forward pass,
# with no gradient-boosting style training. It is limited in rows and features, so we give it
# a recent, fraud-enriched subsample of the training period and the champion's top
# features, and compare both on the *same* out-of-time test set.
#
# Settings: Accelerator = GPU (T4 x2 or P100), Internet = on, IEEE-CIS data attached.
# The TabPFN weights are downloaded from Hugging Face on first use; accept the model licence
# there if prompted.

# %%
# !pip install -q tabpfn "git+https://github.com/JalilSynth/sentinel-fraud-detection.git"

# %%
from pathlib import Path

import numpy as np
import pandas as pd
from tabpfn import TabPFNClassifier

from sentinel.data.ieee_cis import TARGET, TIME_COL, load_ieee_cis
from sentinel.evaluation.metrics import ranking_metrics
from sentinel.features.pipeline import FeatureBuilder, build_raw_features
from sentinel.models.lgbm import global_importance, train_lgbm
from sentinel.split import temporal_split

N_TRAIN = 10_000  # TabPFN context size; raise it if GPU memory allows
N_FEATURES = 100

DATA = next(Path("/kaggle/input").rglob("train_transaction.csv")).parent  # mount path varies
df = load_ieee_cis(DATA)
feats = build_raw_features(df)
split = temporal_split(feats, TIME_COL, gap_days=7)
fb = FeatureBuilder().fit(split.train)
X_tr, X_va, X_te = (fb.transform(p) for p in (split.train, split.valid, split.test))
y_tr, y_va, y_te = (p[TARGET].to_numpy() for p in (split.train, split.valid, split.test))

# %% Champion
booster = train_lgbm(X_tr, y_tr, X_va, y_va)
s_lgbm = booster.predict(X_te, num_iteration=booster.best_iteration)
imp = global_importance(booster, X_va.sample(5_000, random_state=0))
top = imp["feature"][:N_FEATURES].tolist()

# %% Challenger: most recent training rows, frauds up-weighted to 25% of the context
recent = split.train.tail(200_000)
fraud = recent[recent[TARGET] == 1]
legit = recent[recent[TARGET] == 0].sample(N_TRAIN - min(len(fraud), N_TRAIN // 4), random_state=0)
ctx = pd.concat([fraud.tail(N_TRAIN // 4), legit])


def numeric(X: pd.DataFrame) -> np.ndarray:
    X = X[top].copy()
    for c in X.columns:
        if isinstance(X[c].dtype, pd.CategoricalDtype):
            X[c] = X[c].cat.codes.replace(-1, np.nan)
    return X.to_numpy(dtype=np.float32)


clf = TabPFNClassifier(device="cuda")
clf.fit(numeric(fb.transform(ctx)), ctx[TARGET].to_numpy())
s_pfn = np.concatenate(
    [clf.predict_proba(numeric(X_te.iloc[i : i + 5_000]))[:, 1] for i in range(0, len(X_te), 5_000)]
)
# Undo the class-ratio change in the context so probabilities are comparable.
prior_ctx, prior_true = ctx[TARGET].mean(), y_tr.mean()
odds = s_pfn / (1 - s_pfn) * (prior_true / (1 - prior_true)) / (prior_ctx / (1 - prior_ctx))
s_pfn_cal = odds / (1 + odds)

# %%
results = pd.DataFrame(
    {
        "LightGBM (full train)": ranking_metrics(y_te, s_lgbm),
        f"TabPFN ({N_TRAIN:,} rows, {N_FEATURES} feats)": ranking_metrics(y_te, s_pfn_cal),
        "Blend 50/50 rank": ranking_metrics(
            y_te, pd.Series(s_lgbm).rank(pct=True) + pd.Series(s_pfn_cal).rank(pct=True)
        ),
    }
).T
print(results.round(4).to_markdown())
