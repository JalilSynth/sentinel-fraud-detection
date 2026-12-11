import numpy as np
import pandas as pd
import pytest

from sentinel.features.pipeline import FeatureBuilder, build_raw_features
from sentinel.split import temporal_split


def test_temporal_split_is_ordered_with_gap(tx):
    s = temporal_split(tx, "TransactionDT", 0.15, 0.15, gap_days=1)
    assert s.train["TransactionDT"].max() + 86_400 <= s.valid["TransactionDT"].min()
    assert s.valid["TransactionDT"].max() + 86_400 <= s.test["TransactionDT"].min()


def test_split_rejects_bad_fractions(tx):
    with pytest.raises(ValueError):
        temporal_split(tx, "TransactionDT", 0.6, 0.5)


def test_builder_is_fitted_on_train_only(tx):
    feats = build_raw_features(tx)
    s = temporal_split(feats, "TransactionDT")
    fb = FeatureBuilder().fit(s.train)
    test = s.test.copy()
    test["P_emaildomain"] = "never-seen.example"
    X = fb.transform(test)
    assert X["P_emaildomain"].isna().all()  # unseen category is not invented
    assert X["P_emaildomain_freq"].isna().all()
    assert list(X.columns) == fb.columns
    assert "isFraud" not in X.columns and "TransactionDT" not in X.columns


def test_builder_handles_missing_columns(tx):
    fb = FeatureBuilder().fit(build_raw_features(tx))
    row = build_raw_features(tx.head(1)[["TransactionID", "TransactionDT", "TransactionAmt"]])
    X = fb.transform(row)
    assert X.shape == (1, len(fb.columns))
    assert isinstance(X["ProductCD"].dtype, pd.CategoricalDtype)
    assert np.isnan(X["card1_freq"].iloc[0])
