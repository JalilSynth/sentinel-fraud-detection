import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from sentinel.graph.gnn import GnnConfig, NeighborSampler, build_graph, train_gnn  # noqa: E402


def test_sampler_respects_phase_and_seeds(aml):
    edges = aml[0].head(3_000)
    cfg = GnnConfig()
    g = build_graph(edges, cfg)
    split = torch.as_tensor(g.split)
    sampler = NeighborSampler(g, split == 0)
    seeds = torch.nonzero(split == 0).flatten()[:64]
    n, ei, msg, pos = sampler.sample(seeds, (5, 5), torch.Generator().manual_seed(0))
    e = g.src.numel()
    assert bool((split[msg % e] == 0).all())  # no valid/test transfer leaks into training
    assert torch.equal(msg[pos], seeds)
    assert int(ei.max()) < n


def test_tiny_training_run(aml, tmp_path):
    cfg = GnnConfig(
        epochs=1,
        hidden=16,
        batch_size=512,
        fanout=(5, 5),
        eval_fanout=(5, 5),
        max_train_batches=4,
        device="cpu",
    )
    m = train_gnn(aml[0].head(6_000), tmp_path, cfg)
    assert (tmp_path / "gnn.pt").exists() and (tmp_path / "gnn_scores.csv").exists()
    assert 0.0 <= m["test"]["pr_auc"] <= 1.0
