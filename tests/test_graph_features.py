import numpy as np
import pandas as pd
import pytest

from sentinel.graph.features import (
    ALL_FEATURES,
    GRAPH_FEATURES,
    GraphFeatureStore,
    build_features,
    graph_features,
    iter_transactions,
)


def _assert_same(a: pd.DataFrame, b: pd.DataFrame):
    for c in GRAPH_FEATURES:
        x, y = a[c].to_numpy(np.float64), b[c].to_numpy(np.float64)
        assert np.allclose(x, y, rtol=1e-4, atol=1e-2, equal_nan=True), c


@pytest.fixture(scope="module")
def small(aml):
    return aml[0].head(4_000)


def test_columns_and_order(small):
    X = build_features(small)
    assert list(X.columns) == ALL_FEATURES
    assert len(X) == len(small)


def test_batch_equals_streaming(small):
    batch = graph_features(small).reset_index(drop=True)
    store = GraphFeatureStore()
    stream = pd.DataFrame([store.score_and_update(tx) for tx in iter_transactions(small)])
    _assert_same(batch, stream)


def test_no_look_ahead(small):
    """Features of the first rows must not change when later transfers are added."""
    full = graph_features(small)
    head = graph_features(small.head(1_500))
    _assert_same(full.head(1_500), head)


def test_redis_store_matches_memory(small):
    fakeredis = pytest.importorskip("fakeredis")
    from sentinel.stream.redis_store import RedisGraphFeatureStore

    rs = RedisGraphFeatureStore(fakeredis.FakeRedis(decode_responses=True), prefix="t")
    mem = GraphFeatureStore()
    txs = list(iter_transactions(small.head(800)))
    a = pd.DataFrame([rs.score_and_update(tx) for tx in txs])
    b = pd.DataFrame([mem.score_and_update(tx) for tx in txs])
    _assert_same(a, b)
    assert rs.clear() > 0


def test_cycle_signal_is_visible():
    """A -> B then B -> A: the second transfer sees one reverse transfer."""
    tx = pd.DataFrame(
        {
            "ts": [0, 60, 120],
            "src": ["A", "B", "A"],
            "dst": ["B", "A", "B"],
            "amount_usd": [100.0, 99.0, 50.0],
        }
    )
    f = graph_features(tx)
    assert f["reverse_n_prev"].tolist() == [0, 1, 1]
    assert f["pair_n_prev"].tolist() == [0, 0, 1]
    assert f["src_in_cnt_1h"].tolist() == [0, 1, 1]  # money arrived before it left
    assert f["src_out_distinct"].tolist() == [0, 0, 1]
