import json

from fastapi.testclient import TestClient


def test_training_writes_artifacts(artifacts):
    out, m = artifacts
    for f in (
        "model.txt",
        "feature_builder.joblib",
        "velocity_store.joblib",
        "metrics.json",
        "model_card.md",
        "global_importance.csv",
    ):
        assert (out / f).exists(), f
    assert m["champion"]["test"]["pr_auc"] > m["split"]["test"]["fraud_rate"] * 3
    assert json.loads((out / "metrics.json").read_text())["decision"]["threshold"] > 0


def test_api_scores_and_explains(artifacts, monkeypatch, tx):
    out, _ = artifacts
    monkeypatch.setenv("SENTINEL_ARTIFACTS", str(out))
    from sentinel.api.main import app

    last = tx.iloc[-1]
    payload = {
        "TransactionDT": int(last["TransactionDT"]) + 60,
        "TransactionAmt": 950.0,
        "ProductCD": "W",
        "card1": int(last["card1"]),
        "addr1": float(last["addr1"]),
        "D1": float(last["D1"]),
        "P_emaildomain": "protonmail.com",
        "DeviceType": "mobile",
        "C1": 3,
    }
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok", "model_loaded": True}
        r = client.post("/v1/score", json=payload)
        assert r.status_code == 200, r.text
        body = r.json()
        assert 0 <= body["fraud_probability"] <= 1
        assert body["decision"] in {"approve", "review"}
        assert len(body["reasons"]) == 5
        assert body["velocity"]["card1_n_prev"] >= 1
        # History is updated: a second identical call sees one more prior transaction.
        again = client.post("/v1/score", json=payload).json()
        assert again["velocity"]["card1_n_prev"] == body["velocity"]["card1_n_prev"] + 1
        assert client.post("/v1/score", json={"TransactionAmt": 5}).status_code == 422
        assert client.get("/v1/model").json()["dataset"] == "IEEE-CIS"
