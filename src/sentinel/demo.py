"""Data and helpers for the public demo (``streamlit_app.py``).

The demo must start on a free host with no download and no key, so by default it generates a
synthetic AMLworld-shaped world, trains the phase 2 graph model on it (a few seconds) and
serves the agents with the offline rules model or recorded answers (replay mode). Point
``SENTINEL_DEMO_DATA`` / ``SENTINEL_DEMO_ARTIFACTS`` at a real ``*_Trans.csv`` and model to
run it on AMLworld instead.
"""

from __future__ import annotations

import json
import os
from pathlib import Path


def ensure_demo_data(
    root: str | Path | None = None,
    n_accounts: int = 2_000,
    days: int = 12,
    n_attempts: int = 64,
    seed: int = 7,
) -> tuple[Path, Path]:
    """Return ``(transactions_csv, artifacts_dir)``, creating them on first use."""
    env_data, env_art = os.getenv("SENTINEL_DEMO_DATA"), os.getenv("SENTINEL_DEMO_ARTIFACTS")
    if env_data and env_art:
        return Path(env_data), Path(env_art)
    root = Path(root or os.getenv("SENTINEL_DEMO_DIR", "artifacts/demo"))
    data = root / "data" / "DEMO_Trans.csv"
    art = root / "model"
    if not data.exists():
        from sentinel.graph.amlworld import write_amlworld_csv
        from sentinel.graph.synthetic import make_aml_transactions, write_patterns_txt

        data.parent.mkdir(parents=True, exist_ok=True)
        edges, patterns = make_aml_transactions(n_accounts, days, n_attempts, seed=seed)
        write_amlworld_csv(edges, data)
        write_patterns_txt(patterns, data.with_name("DEMO_Patterns.txt"))
    if not (art / "model.txt").exists():
        from sentinel.graph.amlworld import load_amlworld
        from sentinel.graph.train import AmlConfig, train_aml

        edges = load_amlworld(data, data.with_name("DEMO_Patterns.txt"))
        train_aml(edges, art, AmlConfig(num_boost_round=400, dataset_name="synthetic demo"))
    return data, art


def available_llms(replay_file: str | Path | None = None) -> dict[str, str]:
    """Label -> ``SENTINEL_LLM`` spec for the models this host can use right now."""
    opts = {"Rules baseline (offline)": "fake"}
    replay = Path(replay_file) if replay_file else None
    if replay is not None and replay.exists():
        opts = {"Replay recorded LLM answers": f"replay:{replay}", **opts}
    if os.getenv("GROQ_API_KEY"):
        chain = "groq" + (",gemini" if os.getenv("GEMINI_API_KEY") else "") + ",fake"
        opts["Groq free tier (live)"] = chain
    if os.getenv("GEMINI_API_KEY"):
        opts["Gemini free tier (live)"] = "gemini,fake"
    if os.getenv("SENTINEL_DEMO_OLLAMA"):
        opts["Ollama (local)"] = "ollama"
    return opts


def real_results(path: str | Path = "docs/results.json") -> dict | None:
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None
