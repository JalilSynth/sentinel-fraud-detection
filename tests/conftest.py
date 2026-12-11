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


@pytest.fixture(scope="session")
def aml():
    from sentinel.graph.synthetic import make_aml_transactions

    return make_aml_transactions(n_accounts=1_200, days=10, n_attempts=48, seed=5)


@pytest.fixture(scope="session")
def aml_artifacts(aml, tmp_path_factory):
    from sentinel.graph.train import AmlConfig, train_aml

    out = tmp_path_factory.mktemp("aml")
    edges, _ = aml
    metrics = train_aml(
        edges,
        out,
        AmlConfig(num_boost_round=300, early_stopping_rounds=40, dataset_name="synthetic"),
    )
    return out, metrics
