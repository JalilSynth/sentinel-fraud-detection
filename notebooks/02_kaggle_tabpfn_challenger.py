# %% [markdown]
# # TabPFN challenger vs LightGBM champion (Kaggle GPU notebook)
#
# TabPFN is a tabular foundation model (Prior Labs) that predicts in a single forward pass,
# with no gradient-boosting style training. It is limited in rows and features, so we give it
# a recent, fraud-enriched subsample of the training period and the champion's top
# features, and compare both on the *same* out-of-time test set.
#
# Settings: Accelerator = GPU (T4 x2 or P100), Internet = on, IEEE-CIS data attached.
#
# ## Model weights and the TABPFN_TOKEN secret
# The default TabPFN weights (3.5, also 2.5 to 3) are released under a non-commercial licence
# that you accept once with a Prior Labs account. On a laptop TabPFN opens a browser for
# that; Kaggle has no browser, so without a token the download can wait forever (the most
# likely reason the first run stalled for 31 minutes). To use the latest weights:
#
# 1. Sign in at https://ux.priorlabs.ai, open the **License** tab, accept the licence and
#    copy your access token.
# 2. In the Kaggle notebook: **Add-ons > Secrets > Add secret**, label `TABPFN_TOKEN`, paste
#    the token, and tick the checkbox to attach it to this notebook.
#
# Without the secret the notebook falls back to the TabPFN-2 weights (Apache 2.0 with
# attribution, no login) and says so. Either way it checks that the weights load on a tiny
# dataset *before* the slow feature engineering, and stops within a couple of minutes with a
# clear message if they do not.

# %%
# !pip install -q tabpfn tabulate "git+https://github.com/JalilSynth/sentinel-fraud-detection.git"

# %% Weights: resolve the token, never open a browser, fail fast
import os
import threading
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sentinel.data.ieee_cis import TARGET, TIME_COL, load_ieee_cis
from sentinel.evaluation.metrics import ranking_metrics
from sentinel.features.pipeline import FeatureBuilder, build_raw_features
from sentinel.models.lgbm import global_importance, train_lgbm
from sentinel.split import temporal_split

# Feature engineering on 590k rows floods the log with pandas PerformanceWarnings
# (fragmented frames); they are harmless and hid the real error on the first run.
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

os.environ["TABPFN_NO_BROWSER"] = "1"
if not os.environ.get("TABPFN_TOKEN"):
    try:
        from kaggle_secrets import UserSecretsClient

        os.environ["TABPFN_TOKEN"] = UserSecretsClient().get_secret("TABPFN_TOKEN")
    except Exception:  # not on Kaggle, or the secret is not attached
        pass
HAS_TOKEN = bool(os.environ.get("TABPFN_TOKEN"))
if not HAS_TOKEN:
    os.environ["TABPFN_MODEL_VERSION"] = "v2"  # must be set before importing tabpfn
    print(
        "No TABPFN_TOKEN secret found: using the TabPFN-2 weights. Add the secret (see the top"
        " of this notebook) to benchmark the latest TabPFN."
    )

from tabpfn import TabPFNClassifier  # noqa: E402

PREFLIGHT_TIMEOUT_S = 300


def preflight() -> None:
    """Download and load the weights on 200 random rows, with a hard timeout."""
    result: dict = {}

    def run() -> None:
        try:
            rng = np.random.default_rng(0)
            X, y = rng.normal(size=(200, 5)).astype(np.float32), np.arange(200) % 2
            TabPFNClassifier(device="cuda").fit(X, y).predict_proba(X[:10])
            result["ok"] = True
        except Exception as exc:  # noqa: BLE001
            result["error"] = exc

    t0 = time.time()
    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(PREFLIGHT_TIMEOUT_S)
    hint = (
        "Check that Internet is on and a GPU is attached. For the latest weights, accept the"
        " licence at https://ux.priorlabs.ai and add your token as the Kaggle secret"
        " TABPFN_TOKEN (Add-ons > Secrets)."
    )
    if worker.is_alive():
        raise RuntimeError(f"TabPFN weights did not load in {PREFLIGHT_TIMEOUT_S} s. {hint}")
    if "error" in result:
        err = result["error"]
        raise RuntimeError(f"TabPFN could not load its weights: {err!r}. {hint}") from err
    weights = "latest (token)" if HAS_TOKEN else "TabPFN-2 (no token)"
    print(f"TabPFN weights ready in {time.time() - t0:.0f} s: {weights}.")


preflight()

# %% Data and champion features

N_TRAIN = 10_000  # TabPFN context size; raise it if GPU memory allows
N_FEATURES = 100

DATA = next(Path("/kaggle/input").rglob("train_transaction.csv")).parent  # mount path varies
print("IEEE-CIS data in", DATA)
t0 = time.time()
df = load_ieee_cis(DATA)
feats = build_raw_features(df)
split = temporal_split(feats, TIME_COL, gap_days=7)
fb = FeatureBuilder().fit(split.train)
X_tr, X_va, X_te = (fb.transform(p) for p in (split.train, split.valid, split.test))
y_tr, y_va, y_te = (p[TARGET].to_numpy() for p in (split.train, split.valid, split.test))
print(f"Features built in {time.time() - t0:.0f} s; test rows: {len(y_te):,}")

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
PFN_NAME = f"TabPFN{'' if HAS_TOKEN else '-2'} ({N_TRAIN:,} rows, {N_FEATURES} feats)"

# %%
results = pd.DataFrame(
    {
        "LightGBM (full train)": ranking_metrics(y_te, s_lgbm),
        PFN_NAME: ranking_metrics(y_te, s_pfn_cal),
        "Blend 50/50 rank": ranking_metrics(
            y_te, pd.Series(s_lgbm).rank(pct=True) + pd.Series(s_pfn_cal).rank(pct=True)
        ),
    }
).T
print(results.round(4).to_markdown())
