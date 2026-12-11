"""Optional MLflow tracking. A no-op unless mlflow is installed and enabled, so the core
package stays light and runs anywhere (laptop, CI, Kaggle)."""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path


def _enabled(flag: bool | None) -> bool:
    if flag is None:
        flag = os.getenv("SENTINEL_MLFLOW", "0") == "1"
    if not flag:
        return False
    try:
        import mlflow  # noqa: F401
    except ImportError:
        return False
    return True


@contextmanager
def run(name: str, enabled: bool | None = None, experiment: str = "sentinel"):
    if not _enabled(enabled):
        yield None
        return
    import mlflow

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=name) as active:
        yield active


def log(active, params: dict | None = None, metrics: dict | None = None, artifacts_dir=None):
    if active is None:
        return
    import mlflow

    if params:
        mlflow.log_params({k: v for k, v in params.items() if v is not None})
    if metrics:
        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if isinstance(v, int | float)})
    if artifacts_dir and Path(artifacts_dir).exists():
        mlflow.log_artifacts(str(artifacts_dir))
