"""FastAPI scoring service.

SENTINEL_ARTIFACTS=artifacts/ieee uvicorn sentinel.api.main:app --reload
"""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from sentinel import __version__, monitoring
from sentinel.predictor import Predictor

_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = os.getenv("SENTINEL_ARTIFACTS", "artifacts/ieee")
    try:
        _state["predictor"] = Predictor(path)
    except FileNotFoundError:
        _state["predictor"] = None
    yield
    _state.clear()


app = FastAPI(title="Sentinel fraud scoring API", version=__version__, lifespan=lifespan)
if monitoring.ENABLED:
    from prometheus_client import make_asgi_app

    app.mount("/metrics", make_asgi_app())


class Transaction(BaseModel):
    """IEEE-CIS style transaction. Any extra raw column (C1, V258, id_31...) is accepted."""

    model_config = ConfigDict(extra="allow")

    TransactionDT: int = Field(..., description="Seconds from the dataset reference time")
    TransactionAmt: float = Field(..., gt=0)
    ProductCD: str | None = None
    card1: int | None = None
    addr1: float | None = None
    D1: float | None = None
    P_emaildomain: str | None = None
    DeviceType: str | None = None


class Reason(BaseModel):
    feature: str
    value: float | int | str | bool | None
    contribution: float


class Score(BaseModel):
    fraud_probability: float
    decision: str
    threshold: float
    reasons: list[Reason]
    velocity: dict[str, float | None]


def _predictor() -> Predictor:
    p = _state.get("predictor")
    if p is None:
        raise HTTPException(503, "No model loaded; run `sentinel train` and set SENTINEL_ARTIFACTS")
    return p


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": _state.get("predictor") is not None}


@app.get("/v1/model")
def model_info() -> dict:
    m = _predictor().metrics
    return {k: m[k] for k in ("version", "dataset", "champion", "decision", "cost_model")}


@app.post("/v1/score", response_model=Score)
def score(tx: Transaction, update_history: bool = True) -> Score:
    t0 = time.perf_counter()
    out = _predictor().score(tx.model_dump(exclude_none=True), update_history)
    monitoring.record_score(out["fraud_probability"], out["decision"], time.perf_counter() - t0)
    return Score(**out)
