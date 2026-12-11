from sentinel.baf import run_baf
from sentinel.data.baf import make_baf_like


def test_baf_fairness_study(tmp_path):
    r = run_baf(make_baf_like(n=20_000), tmp_path, num_boost_round=150)
    assert 0 <= r["predictive_equality_age"] <= 1
    assert {g["group"] for g in r["fairness_by_age"]} == {"50+", "<50"}
    assert len(r["score_drift_by_month"]) == 8
    assert (tmp_path / "baf_metrics.json").exists()
