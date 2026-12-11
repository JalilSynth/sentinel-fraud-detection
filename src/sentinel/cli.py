"""Command line entry point: ``sentinel --help``."""

from __future__ import annotations

import json
from pathlib import Path

import typer

app = typer.Typer(add_completion=False, help="Sentinel 2.0 fraud detection toolkit.")


@app.command()
def synth(out: Path = Path("data/synthetic"), n_cards: int = 3_000, days: int = 90, seed: int = 7):
    """Write a synthetic IEEE-CIS-shaped dataset (no download needed)."""
    from sentinel.data.synthetic import make_transactions

    out.mkdir(parents=True, exist_ok=True)
    df = make_transactions(n_cards=n_cards, days=days, seed=seed)
    df.to_csv(out / "train_transaction.csv", index=False)
    typer.echo(f"{len(df):,} rows, fraud rate {df['isFraud'].mean():.2%} -> {out}")


@app.command()
def train(
    data_dir: Path = typer.Option(Path("data/raw/ieee-cis"), help="Folder with train_*.csv"),
    out: Path = Path("artifacts/ieee"),
    nrows: int | None = typer.Option(None, help="Use only the earliest N rows (quick runs)"),
    gap_days: float = 7.0,
    fp_cost: float = typer.Option(5.0, help="Cost of reviewing a legit transaction"),
    mlflow: bool = typer.Option(False, help="Log the run to MLflow (needs the tracking extra)"),
    dataset_name: str = typer.Option("IEEE-CIS", help="Label used in the model card"),
):
    """Train the champion model and write artifacts plus a model card."""
    from sentinel.data.ieee_cis import load_ieee_cis
    from sentinel.evaluation.cost import CostModel
    from sentinel.train import TrainConfig
    from sentinel.train import train as run

    df = load_ieee_cis(data_dir, nrows=nrows)
    cfg = TrainConfig(
        gap_days=gap_days,
        cost=CostModel(false_positive_cost=fp_cost, true_positive_cost=fp_cost),
        dataset_name=dataset_name,
        mlflow=mlflow,
    )
    m = run(df, out, cfg)
    t, d = m["champion"]["test"], m["decision"]["test_at_cost_threshold"]
    typer.echo(
        f"Test PR-AUC {t['pr_auc']:.4f} | recall@1%FPR {t['recall_at_1pct_fpr']:.3f} | "
        f"savings {d['savings_pct']:.1%} | artifacts -> {out}"
    )


@app.command("train-baf")
def train_baf(
    data_dir: Path = Path("data/raw/baf"),
    variant: str = "Base",
    out: Path = Path("artifacts/baf"),
    drop_protected: bool = False,
):
    """Fairness (predictive equality by age) and drift study on BAF."""
    from sentinel.baf import run_baf
    from sentinel.data.baf import load_baf

    r = run_baf(load_baf(data_dir, variant), out / variant, drop_protected=drop_protected)
    typer.echo(json.dumps({k: r[k] for k in ("test", "predictive_equality_age")}, indent=2))


@app.command()
def serve(artifacts: Path = Path("artifacts/ieee"), host: str = "127.0.0.1", port: int = 8000):
    """Run the scoring API."""
    import os

    import uvicorn

    os.environ["SENTINEL_ARTIFACTS"] = str(artifacts)
    uvicorn.run("sentinel.api.main:app", host=host, port=port)


# --------------------------------------------------------------------------- phase 2: graphs
def _load_edges(data: Path, patterns: Path | None, nrows: int | None):
    from sentinel.graph.amlworld import load_amlworld

    if patterns is None:
        guess = data.with_name(data.name.replace("_Trans.csv", "_Patterns.txt"))
        patterns = guess if guess.exists() else None
    return load_amlworld(data, patterns, nrows=nrows)


@app.command("aml-synth")
def aml_synth(
    out: Path = Path("data/aml-synthetic"),
    n_accounts: int = 3_000,
    days: int = 12,
    n_attempts: int = 80,
    seed: int = 7,
):
    """Write synthetic AMLworld-shaped files (SYNTH_Trans.csv + SYNTH_Patterns.txt)."""
    from sentinel.graph.amlworld import write_amlworld_csv
    from sentinel.graph.synthetic import make_aml_transactions, write_patterns_txt

    out.mkdir(parents=True, exist_ok=True)
    edges, patterns = make_aml_transactions(n_accounts, days, n_attempts, seed=seed)
    write_amlworld_csv(edges, out / "SYNTH_Trans.csv")
    write_patterns_txt(patterns, out / "SYNTH_Patterns.txt")
    typer.echo(
        f"{len(edges):,} transfers, {edges['src'].nunique():,} senders, "
        f"laundering rate {edges['is_laundering'].mean():.2%} -> {out}"
    )


@app.command("aml-train")
def aml_train(
    data: Path = typer.Option(Path("data/raw/amlworld/HI-Small_Trans.csv"), help="*_Trans.csv"),
    patterns: Path | None = typer.Option(None, help="*_Patterns.txt (found automatically)"),
    out: Path = Path("artifacts/aml"),
    nrows: int | None = None,
    dataset_name: str = "AMLworld HI-Small",
):
    """Train LightGBM on transfers with and without graph features; write a model card."""
    from sentinel.graph.train import AmlConfig, train_aml

    m = train_aml(_load_edges(data, patterns, nrows), out, AmlConfig(dataset_name=dataset_name))
    e, g = m["models"]["edge_only"]["test"], m["models"]["graph"]["test"]
    typer.echo(
        f"Test F1 edge-only {e['f1']:.3f} -> with graph features {g['f1']:.3f} "
        f"(PR-AUC {e['pr_auc']:.3f} -> {g['pr_auc']:.3f}) | artifacts -> {out}"
    )


@app.command("aml-gnn")
def aml_gnn(
    data: Path = typer.Option(Path("data/raw/amlworld/HI-Small_Trans.csv"), help="*_Trans.csv"),
    patterns: Path | None = None,
    out: Path = Path("artifacts/aml"),
    nrows: int | None = None,
    epochs: int = 20,
    batch_size: int = 2_048,
    device: str = "auto",
):
    """Train the PNA graph neural network (needs the gnn extra; GPU recommended)."""
    from sentinel.graph.gnn import GnnConfig, train_gnn

    cfg = GnnConfig(epochs=epochs, batch_size=batch_size, device=device)
    m = train_gnn(_load_edges(data, patterns, nrows), out, cfg)
    t = m["test"]
    typer.echo(f"GNN test F1 {t['f1']:.3f} | PR-AUC {t['pr_auc']:.3f} | artifacts -> {out}")


@app.command("aml-explain")
def aml_explain(
    account: str = typer.Argument(None, help="Account id like 10_8000EBD30; default: a cycle"),
    data: Path = typer.Option(Path("data/raw/amlworld/HI-Small_Trans.csv"), help="*_Trans.csv"),
    patterns: Path | None = None,
    nrows: int | None = None,
    days: float = 7.0,
    out: Path = Path("artifacts/aml/ring.html"),
    scores: Path | None = typer.Option(None, help="CSV with edge_id,score (e.g. gnn_scores.csv)"),
):
    """Find laundering motifs around an account and render them as an HTML graph."""
    import pandas as pd

    from sentinel.graph.patterns import explain_account
    from sentinel.graph.viz import write_subgraph_html

    edges = _load_edges(data, patterns, nrows)
    around = None
    if account is None:
        bad = edges[edges["is_laundering"] == 1]
        if "pattern" in bad and (bad["pattern"] == "CYCLE").any():
            bad = bad[bad["pattern"] == "CYCLE"]
        first = bad.iloc[0]
        account, around = str(first["src"]), int(first["ts"])
        typer.echo(f"No account given; using {account} (first laundering transfer)")
    else:
        mine = edges[(edges["src"].astype(str) == account) | (edges["dst"].astype(str) == account)]
        if mine.empty:
            raise typer.BadParameter(f"account {account} not found")
        around = int(mine.loc[mine["is_laundering"].idxmax(), "ts"])
    res = explain_account(edges, account, around_ts=around, days=days)
    sc = None
    if scores is not None:
        s = pd.read_csv(scores).set_index("edge_id")["score"]
        sc = res["subgraph"]["edge_id"].map(s)
    write_subgraph_html(out, res["subgraph"], account, res["findings"], scores=sc)
    for f in res["findings"]:
        typer.echo(f"{f['pattern']:<15} {f['detail']} (${f['total_usd']:,.0f})")
    typer.echo(f"{len(res['findings'])} motif(s); graph -> {out}")


@app.command("neo4j-load")
def neo4j_load(
    data: Path = typer.Option(Path("data/raw/amlworld/HI-Small_Trans.csv"), help="*_Trans.csv"),
    patterns: Path | None = None,
    nrows: int | None = None,
    uri: str = typer.Option("bolt://localhost:7687", envvar="NEO4J_URI"),
    user: str = typer.Option("neo4j", envvar="NEO4J_USER"),
    password: str = typer.Option("sentinel-dev", envvar="NEO4J_PASSWORD"),
    aura_sample: bool = typer.Option(False, help="Sample to fit AuraDB Free limits"),
    scores: Path | None = typer.Option(None, help="CSV with edge_id,score to store on edges"),
):
    """Load transfers into Neo4j (needs the neo4j extra and a running database)."""
    import pandas as pd
    from neo4j import GraphDatabase

    from sentinel.graph.neo4j_store import load_edges, sample_for_aura

    edges = _load_edges(data, patterns, nrows)
    if aura_sample:
        edges = sample_for_aura(edges)
    sc = pd.read_csv(scores).set_index("edge_id")["score"] if scores else None
    with GraphDatabase.driver(uri, auth=(user, password)) as driver:
        r = load_edges(driver, edges, sc, progress=lambda n: typer.echo(f"  {n:,} transfers"))
    typer.echo(f"Loaded {r['accounts']:,} accounts and {r['transfers']:,} transfers into {uri}")


@app.command("stream-produce")
def stream_produce(
    data: Path = typer.Option(Path("data/raw/amlworld/HI-Small_Trans.csv"), help="*_Trans.csv"),
    nrows: int | None = None,
    bootstrap: str = typer.Option("localhost:19092", envvar="SENTINEL_KAFKA"),
    topic: str = "transactions",
    rate: float | None = typer.Option(200.0, help="Messages per second (0 = as fast as possible)"),
    limit: int | None = None,
):
    """Replay transfers into Redpanda in time order."""
    from sentinel.graph.features import iter_transactions
    from sentinel.stream.bus import KafkaBus
    from sentinel.stream.scorer import replay

    edges = _load_edges(data, None, nrows)
    n = replay(KafkaBus(bootstrap), iter_transactions(edges), topic, rate or None, limit)
    typer.echo(f"Published {n:,} transfers to {topic} on {bootstrap}")


@app.command("stream-score")
def stream_score(
    artifacts: Path = Path("artifacts/aml"),
    bootstrap: str = typer.Option("localhost:19092", envvar="SENTINEL_KAFKA"),
    redis_url: str = typer.Option("redis://localhost:6379/0", envvar="SENTINEL_REDIS"),
    topic: str = "transactions",
    alerts_topic: str = "alerts",
    group: str = "sentinel-scorer",
    max_messages: int | None = None,
    idle_timeout: float = typer.Option(30.0, help="Stop after this many idle seconds (0 = never)"),
    reset: bool = typer.Option(False, help="Clear the Redis feature state first"),
):
    """Consume transfers, update Redis features, score them and publish alerts."""
    from sentinel.stream.bus import KafkaBus
    from sentinel.stream.redis_store import RedisGraphFeatureStore
    from sentinel.stream.scorer import AmlModel, StreamScorer

    store = RedisGraphFeatureStore.from_url(redis_url)
    if reset:
        store.clear()
    bus = KafkaBus(bootstrap)
    scorer = StreamScorer(AmlModel(artifacts), store, bus, alerts_topic)

    def show(r):
        if r["decision"] == "alert":
            top = r["reasons"][0]["feature"] if r.get("reasons") else ""
            typer.echo(
                f"ALERT {r['src']} -> {r['dst']} ${r['amount_usd']:,.0f} "
                f"score {r['score']:.3f} ({top})"
            )

    msgs = bus.consume(topic, group, max_messages, idle_timeout=idle_timeout or None)
    summary = scorer.run(msgs, show)
    bus.flush()
    typer.echo(json.dumps(summary))


@app.command("stream-demo")
def stream_demo(
    data: Path = typer.Option(Path("data/aml-synthetic/SYNTH_Trans.csv"), help="*_Trans.csv"),
    artifacts: Path = Path("artifacts/aml-synthetic"),
    nrows: int | None = None,
    limit: int | None = typer.Option(None, help="Score only the last N transfers"),
    out: Path = Path("artifacts/aml-synthetic/alerts.jsonl"),
):
    """Replay + score in one process (in-memory bus and store): no Docker needed."""
    from sentinel.graph.features import GraphFeatureStore, iter_transactions
    from sentinel.stream.bus import InMemoryBus
    from sentinel.stream.scorer import AmlModel, StreamScorer, replay

    edges = _load_edges(data, None, nrows)
    labels = dict(zip(edges["edge_id"], edges["is_laundering"], strict=True))
    bus = InMemoryBus()
    replay(bus, iter_transactions(edges))
    store = GraphFeatureStore()
    scorer = StreamScorer(AmlModel(artifacts), store, bus)
    msgs = list(bus.consume("transactions", "demo"))
    warm = len(msgs) - limit if limit else 0
    for tx in msgs[:warm]:
        store.update(tx)
    caught = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for tx in msgs[warm:]:
            r = scorer.process(tx)
            if r["decision"] == "alert":
                r["label"] = int(labels.get(r["edge_id"], 0))
                caught += r["label"]
                fh.write(json.dumps(r, default=str) + "\n")
    s = scorer.summary()
    precision = caught / s["alerts"] if s["alerts"] else 0.0
    typer.echo(
        f"{s['scored']:,} scored, {s['alerts']:,} alerts ({precision:.0%} true laundering), "
        f"{s['mean_latency_ms']:.2f} ms/transfer -> {out}"
    )


if __name__ == "__main__":
    app()
