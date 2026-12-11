"""PNA graph neural network for laundering detection on transfers (edge classification).

Follows the recipe that works best on AMLworld in the literature (Egressy et al., "Provably
Powerful Graph Neural Networks for Directed Multigraphs", AAAI 2024, and the IBM Multi-GNN
code): PNA message passing with edge features, reverse message passing (each transfer is
also seen by its sender), edge updates after every layer, and a classifier on
``[h_sender, h_receiver, e_transfer]``.

Training is mini-batched with a small built-in neighbour sampler (vectorised in torch), so no
compiled extension such as ``pyg-lib`` or ``torch-sparse`` is needed: ``pip install
torch torch_geometric`` is enough, on a laptop CPU for the synthetic data or on a free Kaggle
GPU for HI-Small (about 5M transfers).

Install: ``pip install -e ".[gnn]"``.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch_geometric.nn import PNAConv

from sentinel.evaluation.metrics import ranking_metrics
from sentinel.graph.amlworld import CURRENCIES, PAYMENT_FORMATS, TARGET
from sentinel.graph.features import EDGE_NUMERIC, edge_features
from sentinel.graph.train import best_f1_threshold, f1_report, recall_by_pattern


@dataclass
class GnnConfig:
    hidden: int = 64
    layers: int = 2
    fanout: tuple[int, ...] = (30, 15)
    batch_size: int = 2_048
    epochs: int = 20
    patience: int = 4
    lr: float = 5e-4
    positive_weight: float = 7.0  # class weight of laundering transfers in the loss
    dropout: float = 0.1
    valid_frac: float = 0.2
    test_frac: float = 0.2
    eval_fanout: tuple[int, ...] = (60, 30)
    seed: int = 42
    device: str = "auto"
    max_train_batches: int | None = None  # cap per epoch for quick runs


# --------------------------------------------------------------------------- data
@dataclass
class GraphTensors:
    n_nodes: int
    src: torch.Tensor  # [E] forward transfers
    dst: torch.Tensor
    edge_attr: torch.Tensor  # [E, F] standardised
    y: torch.Tensor  # [E]
    ts: np.ndarray
    split: np.ndarray  # 0 train, 1 valid, 2 test


def edge_matrix(edges: pd.DataFrame) -> np.ndarray:
    """Numeric edge features + one-hot format and currency + scaled time of the transfer."""
    ef = edge_features(edges)
    num = ef[EDGE_NUMERIC].to_numpy(np.float32)
    num = np.nan_to_num(num, nan=1.0)
    fmt = pd.get_dummies(ef["payment_format"]).reindex(columns=PAYMENT_FORMATS, fill_value=0)
    cur = pd.get_dummies(ef["pay_currency"]).reindex(columns=CURRENCIES, fill_value=0)
    ts = edges["ts"].to_numpy(np.float64)
    t_rel = ((ts - ts.min()) / max(np.ptp(ts), 1.0)).astype(np.float32)[:, None]
    return np.hstack([num, fmt.to_numpy(np.float32), cur.to_numpy(np.float32), t_rel])


def time_split(ts: np.ndarray, valid_frac: float, test_frac: float) -> np.ndarray:
    """Same boundaries as :func:`sentinel.split.temporal_split` (time quantiles, no gap)."""
    t_valid = np.quantile(ts, 1 - valid_frac - test_frac)
    t_test = np.quantile(ts, 1 - test_frac)
    return np.where(ts < t_valid, 0, np.where(ts < t_test, 1, 2)).astype(np.int8)


def build_graph(edges: pd.DataFrame, cfg: GnnConfig) -> GraphTensors:
    edges = edges.sort_values("ts", kind="stable").reset_index(drop=True)
    n = len(edges)
    codes, uniq = pd.factorize(
        np.concatenate([edges["src"].astype(str).to_numpy(), edges["dst"].astype(str).to_numpy()])
    )
    ts = edges["ts"].to_numpy(np.int64)
    split = time_split(ts, cfg.valid_frac, cfg.test_frac)
    x = edge_matrix(edges)
    mu, sd = x[split == 0].mean(0), x[split == 0].std(0) + 1e-6  # train statistics only
    x = (x - mu) / sd
    return GraphTensors(
        n_nodes=len(uniq),
        src=torch.as_tensor(codes[:n], dtype=torch.long),
        dst=torch.as_tensor(codes[n:], dtype=torch.long),
        edge_attr=torch.as_tensor(x, dtype=torch.float32),
        y=torch.tensor(edges[TARGET].to_numpy(), dtype=torch.long),
        ts=ts,
        split=split,
    )


# --------------------------------------------------------------------------- sampler
class NeighborSampler:
    """Uniform k-hop sampler over a message-passing graph with reverse edges.

    Message edges ``0..E-1`` are the transfers (sender -> receiver) and ``E..2E-1`` their
    reverses, flagged by an extra feature, so each account aggregates both what it received
    and what it sent. ``allowed`` masks which transfers exist in this phase (the valid graph
    contains train and valid transfers, never test ones).
    """

    def __init__(self, g: GraphTensors, allowed: torch.Tensor):
        e = g.src.numel()
        fwd = torch.nonzero(allowed, as_tuple=False).flatten()
        eids = torch.cat([fwd, fwd + e])
        msg_src = torch.cat([g.src, g.dst])
        msg_dst = torch.cat([g.dst, g.src])
        order = torch.argsort(msg_dst[eids], stable=True)
        self.col = eids[order]  # message edge ids grouped by receiving node
        counts = torch.bincount(msg_dst[eids], minlength=g.n_nodes)
        self.rowptr = torch.cat([torch.zeros(1, dtype=torch.long), counts.cumsum(0)])
        self.msg_src, self.msg_dst, self.e = msg_src, msg_dst, e
        self.n_nodes = g.n_nodes

    def in_degree(self) -> torch.Tensor:
        return self.rowptr[1:] - self.rowptr[:-1]

    def _sample_hop(self, nodes: torch.Tensor, k: int, gen: torch.Generator) -> torch.Tensor:
        start, deg = self.rowptr[nodes], self.rowptr[nodes + 1] - self.rowptr[nodes]
        take = torch.clamp(deg, max=k)
        total = int(take.sum())
        if total == 0:
            return torch.empty(0, dtype=torch.long)
        rep_start = torch.repeat_interleave(start, take)
        rep_deg = torch.repeat_interleave(deg, take)
        first = torch.repeat_interleave(torch.cumsum(take, 0) - take, take)
        local = torch.arange(total) - first
        rnd = (torch.rand(total, generator=gen) * rep_deg).long()
        offset = torch.where(rep_deg <= k, local, rnd)
        return torch.unique(self.col[rep_start + offset])

    def sample(self, seed_eids: torch.Tensor, fanout, gen: torch.Generator):
        """Subgraph around a batch of seed transfers.

        Returns local node count, local message edge index, the message edge ids (to gather
        features) and the positions of the seed transfers among the message edges.
        """
        seed_nodes = torch.unique(torch.cat([self.msg_src[seed_eids], self.msg_dst[seed_eids]]))
        frontier, msg = seed_nodes, [seed_eids, seed_eids + self.e]
        for k in fanout:
            got = self._sample_hop(frontier, k, gen)
            msg.append(got)
            frontier = torch.unique(self.msg_src[got])
        msg_eids = torch.unique(torch.cat(msg))
        nodes = torch.unique(torch.cat([self.msg_src[msg_eids], self.msg_dst[msg_eids]]))
        mapping = torch.full((self.n_nodes,), -1, dtype=torch.long)
        mapping[nodes] = torch.arange(nodes.numel())
        edge_index = torch.stack([mapping[self.msg_src[msg_eids]], mapping[self.msg_dst[msg_eids]]])
        seed_pos = torch.searchsorted(msg_eids, seed_eids)
        return nodes.numel(), edge_index, msg_eids, seed_pos


# --------------------------------------------------------------------------- model
class PNAEdgeClassifier(nn.Module):
    def __init__(
        self,
        edge_dim: int,
        deg: torch.Tensor,
        hidden: int = 64,
        layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.node_emb = nn.Linear(1, hidden)
        self.edge_emb = nn.Linear(edge_dim + 1, hidden)  # +1: reverse-direction flag
        self.convs, self.norms, self.edge_mlps = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for _ in range(layers):
            self.convs.append(
                PNAConv(
                    hidden,
                    hidden,
                    aggregators=["mean", "min", "max", "std"],
                    scalers=["identity", "amplification", "attenuation"],
                    deg=deg,
                    edge_dim=hidden,
                    towers=4,
                    pre_layers=1,
                    post_layers=1,
                    divide_input=False,
                )
            )
            self.norms.append(nn.BatchNorm1d(hidden))
            self.edge_mlps.append(
                nn.Sequential(nn.Linear(3 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
            )
        self.head = nn.Sequential(
            nn.Linear(3 * hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 2),
        )

    def forward(self, n_nodes, edge_index, edge_attr, seed_pos):
        h = self.node_emb(torch.ones(n_nodes, 1, device=edge_attr.device))
        e = self.edge_emb(edge_attr)
        src, dst = edge_index
        for conv, norm, emlp in zip(self.convs, self.norms, self.edge_mlps, strict=True):
            h = (h + torch.relu(norm(conv(h, edge_index, e)))) / 2
            e = e + emlp(torch.cat([h[src], h[dst], e], dim=-1)) / 2
        s = seed_pos
        return self.head(torch.cat([h[src[s]], h[dst[s]], e[s]], dim=-1))


# --------------------------------------------------------------------------- training
def _device(cfg: GnnConfig) -> torch.device:
    if cfg.device != "auto":
        return torch.device(cfg.device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _msg_attr(g: GraphTensors, msg_eids: torch.Tensor) -> torch.Tensor:
    e = g.src.numel()
    is_rev = (msg_eids >= e).float().unsqueeze(1)
    return torch.cat([g.edge_attr[msg_eids % e], is_rev], dim=1)


@torch.no_grad()
def predict(model, g, sampler, eids, cfg, device, gen) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, eids.numel(), cfg.batch_size):
        seeds = eids[i : i + cfg.batch_size]
        n, ei, msg, pos = sampler.sample(seeds, cfg.eval_fanout, gen)
        logits = model(n, ei.to(device), _msg_attr(g, msg).to(device), pos.to(device))
        out.append(torch.softmax(logits, 1)[:, 1].cpu())
    return torch.cat(out).numpy() if out else np.empty(0)


def train_gnn(edges: pd.DataFrame, out_dir: str | Path, cfg: GnnConfig | None = None) -> dict:
    cfg = cfg or GnnConfig()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    device = _device(cfg)
    t0 = time.time()

    edges = edges.sort_values("ts", kind="stable").reset_index(drop=True)
    g = build_graph(edges, cfg)
    split = torch.as_tensor(g.split)
    samplers = {
        "train": NeighborSampler(g, split == 0),
        "valid": NeighborSampler(g, split <= 1),
        "test": NeighborSampler(g, split <= 2),
    }
    ids = {name: torch.nonzero(split == k).flatten() for k, name in enumerate(samplers)}
    deg_hist = torch.bincount(samplers["train"].in_degree())
    model = PNAEdgeClassifier(
        g.edge_attr.shape[1], deg_hist, cfg.hidden, cfg.layers, cfg.dropout
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor([1.0, cfg.positive_weight], device=device))
    y = {k: g.y[v].numpy() for k, v in ids.items()}

    history, best, best_state, bad_epochs = [], -1.0, None, 0
    for epoch in range(cfg.epochs):
        model.train()
        perm = ids["train"][torch.randperm(ids["train"].numel(), generator=gen)]
        losses = []
        for b, i in enumerate(range(0, perm.numel(), cfg.batch_size)):
            if cfg.max_train_batches and b >= cfg.max_train_batches:
                break
            seeds = perm[i : i + cfg.batch_size]
            n, ei, msg, pos = samplers["train"].sample(seeds, cfg.fanout, gen)
            logits = model(n, ei.to(device), _msg_attr(g, msg).to(device), pos.to(device))
            loss = loss_fn(logits, g.y[seeds].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        s_va = predict(model, g, samplers["valid"], ids["valid"], cfg, device, gen)
        pr_auc = ranking_metrics(y["valid"], s_va)["pr_auc"]
        _, f1 = best_f1_threshold(y["valid"], s_va)
        history.append(
            {
                "epoch": epoch,
                "loss": float(np.mean(losses)),
                "valid_pr_auc": pr_auc,
                "valid_best_f1": f1,
                "seconds": round(time.time() - t0, 1),
            }
        )
        print(f"epoch {epoch:02d} loss {np.mean(losses):.4f} valid PR-AUC {pr_auc:.4f} F1 {f1:.4f}")
        if pr_auc > best:
            best, bad_epochs = pr_auc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                break

    model.load_state_dict(best_state)
    s_va = predict(model, g, samplers["valid"], ids["valid"], cfg, device, gen)
    s_te = predict(model, g, samplers["test"], ids["test"], cfg, device, gen)
    thr, _ = best_f1_threshold(y["valid"], s_va)
    test_rows = edges.iloc[ids["test"].numpy()]
    metrics = {
        "model": "PNA (reverse message passing + edge updates)",
        "config": asdict(cfg),
        "device": str(device),
        "n_nodes": g.n_nodes,
        "n_edges": int(g.src.numel()),
        "valid": f1_report(y["valid"], s_va, thr),
        "test": {**f1_report(y["test"], s_te, thr), **ranking_metrics(y["test"], s_te)},
        "test_recall_by_pattern": recall_by_pattern(test_rows, s_te, thr),
        "history": history,
        "train_seconds": round(time.time() - t0, 1),
    }
    torch.save(
        {
            "state_dict": best_state,
            "config": asdict(cfg),
            "deg": deg_hist,
            "edge_dim": g.edge_attr.shape[1],
        },
        out / "gnn.pt",
    )
    pd.DataFrame(
        {
            "edge_id": np.concatenate(
                [edges["edge_id"].to_numpy()[ids[k].numpy()] for k in ("valid", "test")]
            ),
            "split": ["valid"] * len(s_va) + ["test"] * len(s_te),
            "score": np.concatenate([s_va, s_te]),
        }
    ).to_csv(out / "gnn_scores.csv", index=False)
    (out / "gnn_metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    return metrics
