import pytest

from sentinel.data.synthetic import make_transactions


@pytest.fixture(scope="session")
def tx():
    return make_transactions(n_cards=400, days=40, seed=11)


@pytest.fixture(scope="session")
def artifacts(tx, tmp_path_factory):
    from sentinel.train import TrainConfig, train

    out = tmp_path_factory.mktemp("artifacts")
    metrics = train(tx, out, TrainConfig(gap_days=1, num_boost_round=200, early_stopping_rounds=30))
    return out, metrics
