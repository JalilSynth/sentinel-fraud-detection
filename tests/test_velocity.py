import numpy as np
import pandas as pd

from sentinel.features.keys import add_keys
from sentinel.features.velocity import VelocityStore, add_velocity_features, velocity_feature_names


def test_offline_matches_online(tx):
    sample = tx.head(3_000)
    offline = add_velocity_features(add_keys(sample))
    store = VelocityStore()
    online = pd.DataFrame([store.score_and_update(r) for r in sample.to_dict("records")])
    for col in velocity_feature_names():
        np.testing.assert_allclose(
            offline[col].to_numpy(dtype=float),
            online[col].to_numpy(dtype=float),
            rtol=1e-4,
            equal_nan=True,
            err_msg=col,
        )


def test_features_only_look_backwards(tx):
    sample = tx.head(2_000).copy()
    before = add_velocity_features(add_keys(sample))
    later = sample.index[1_000:]
    sample.loc[later, "TransactionAmt"] = sample.loc[later, "TransactionAmt"] * 100
    after = add_velocity_features(add_keys(sample))
    cols = velocity_feature_names()
    pd.testing.assert_frame_equal(before.loc[:999, cols], after.loc[:999, cols])


def test_window_counts_on_toy_data():
    df = pd.DataFrame(
        {
            "TransactionDT": [0, 1_000, 3_000, 4_000, 100_000],
            "TransactionAmt": [10.0, 20.0, 30.0, 40.0, 50.0],
            "card1": [1, 1, 1, 2, 1],
        }
    )
    out = add_velocity_features(df, keys=("card1",))
    assert out["card1_cnt_1h"].tolist() == [0, 1, 2, 0, 0]
    assert out["card1_amt_sum_1h"].tolist() == [0, 10, 30, 0, 0]
    assert out["card1_cnt_7d"].tolist() == [0, 1, 2, 0, 3]
    assert np.isnan(out["card1_secs_since_prev"][0])
    assert out["card1_secs_since_prev"][2] == 2_000
    assert out["card1_amt_to_mean"][2] == 30 / 15


def test_missing_key_gives_nan():
    df = pd.DataFrame(
        {"TransactionDT": [0, 10], "TransactionAmt": [1.0, 2.0], "card1": [np.nan, np.nan]}
    )
    out = add_velocity_features(df, keys=("card1",))
    assert out["card1_cnt_24h"].isna().all()
