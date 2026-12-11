"""LightGBM champion and a logistic-regression baseline.

No SMOTE: oversampling distorts predicted probabilities (which the cost threshold relies on)
and brings little for gradient-boosted trees. Imbalance is handled by the evaluation and the
threshold instead.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DEFAULT_PARAMS: dict = {
    "objective": "binary",
    "learning_rate": 0.03,
    "num_leaves": 127,
    "min_child_samples": 50,
    "feature_fraction": 0.5,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "metric": "average_precision",
    "verbosity": -1,
    "seed": 42,
}


def train_lgbm(
    X_train: pd.DataFrame,
    y_train,
    X_valid: pd.DataFrame,
    y_valid,
    params: dict | None = None,
    num_boost_round: int = 3_000,
    early_stopping_rounds: int = 200,
) -> lgb.Booster:
    p = {**DEFAULT_PARAMS, **(params or {})}
    dtrain = lgb.Dataset(X_train, label=np.asarray(y_train), free_raw_data=False)
    dvalid = lgb.Dataset(X_valid, label=np.asarray(y_valid), reference=dtrain)
    return lgb.train(
        p,
        dtrain,
        num_boost_round=num_boost_round,
        valid_sets=[dvalid],
        valid_names=["valid"],
        callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
    )


def train_baseline(X_train: pd.DataFrame, y_train):
    """Logistic regression on numeric columns, imputed and scaled with train statistics."""
    num = X_train.select_dtypes("number").columns.tolist()
    model = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(max_iter=2_000),
    )
    model.fit(X_train[num], np.asarray(y_train))
    model.feature_names_ = num
    return model


def predict_baseline(model, X: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(X[model.feature_names_])[:, 1]


def reason_codes(booster: lgb.Booster, X: pd.DataFrame, top_k: int = 5) -> list[list[dict]]:
    """Per-row top contributions (TreeSHAP values computed natively by LightGBM)."""
    contrib = booster.predict(X, pred_contrib=True)[:, :-1]  # last column is the bias
    names = X.columns
    out = []
    for i in range(len(X)):
        idx = np.argsort(-np.abs(contrib[i]))[:top_k]
        out.append(
            [
                {
                    "feature": names[j],
                    "value": _jsonable(X.iloc[i, j]),
                    "contribution": round(float(contrib[i, j]), 4),
                }
                for j in idx
            ]
        )
    return out


def global_importance(booster: lgb.Booster, X: pd.DataFrame) -> pd.DataFrame:
    contrib = booster.predict(X, pred_contrib=True)[:, :-1]
    return (
        pd.DataFrame({"feature": X.columns, "mean_abs_shap": np.abs(contrib).mean(axis=0)})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )


def _jsonable(v):
    if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA:
        return None
    if isinstance(v, np.generic):
        return v.item()
    return v if isinstance(v, int | float | str | bool) else str(v)
