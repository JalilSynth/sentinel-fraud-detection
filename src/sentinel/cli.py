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


if __name__ == "__main__":
    app()
