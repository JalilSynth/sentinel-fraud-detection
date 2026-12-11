import json

from sentinel.graph.features import GraphFeatureStore, iter_transactions
from sentinel.stream.bus import InMemoryBus
from sentinel.stream.scorer import AmlModel, StreamScorer, replay


def test_graph_features_beat_edge_only(aml_artifacts):
    out, m = aml_artifacts
    for f in ("model.txt", "metrics.json", "model_card.md", "global_importance.csv"):
        assert (out / f).exists(), f
    edge, graph = m["models"]["edge_only"]["test"], m["models"]["graph"]["test"]
    assert graph["pr_auc"] > edge["pr_auc"]
    assert graph["f1"] > 0.5
    assert m["models"]["graph"]["test_recall_by_pattern"]
    assert json.loads((out / "metrics.json").read_text())["threshold"] > 0


def test_stream_scorer_raises_alerts(aml, aml_artifacts):
    edges, _ = aml
    out, _ = aml_artifacts
    bus = InMemoryBus()
    n = replay(bus, iter_transactions(edges))
    assert n == len(edges) == bus.size("transactions")
    scorer = StreamScorer(AmlModel(out), GraphFeatureStore(), bus)
    labels = dict(zip(edges["edge_id"], edges["is_laundering"], strict=True))
    msgs = list(bus.consume("transactions", "test"))
    results = [scorer.process(tx) for tx in msgs[-3_000:]]
    alerts = [r for r in results if r["decision"] == "alert"]
    assert alerts and bus.size("alerts") == len(alerts)
    assert all(r["reasons"] for r in alerts)
    hit = sum(labels[r["edge_id"]] for r in alerts) / len(alerts)
    assert hit > 0.1  # cold-started store, so far from the batch precision but well above base rate
