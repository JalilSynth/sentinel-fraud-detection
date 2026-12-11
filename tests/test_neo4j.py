import pandas as pd

from sentinel.graph.neo4j_store import (
    CREATE_TRANSFERS,
    GraphQueries,
    export_admin_csv,
    load_edges,
    sample_for_aura,
)


class FakeSession:
    def __init__(self, log, rows=None):
        self.log, self.rows = log, rows or []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def run(self, query, **params):
        self.log.append((query, params))
        return self.rows


class FakeDriver:
    def __init__(self, rows=None):
        self.log, self.rows = [], rows

    def session(self, database=None):
        return FakeSession(self.log, self.rows)


def test_load_batches_everything(aml):
    edges = aml[0].head(2_500)
    d = FakeDriver()
    r = load_edges(d, edges, batch_size=1_000)
    assert r["transfers"] == 2_500
    batches = [p["rows"] for q, p in d.log if q == CREATE_TRANSFERS]
    assert [len(b) for b in batches] == [1_000, 1_000, 500]
    assert set(batches[0][0]) >= {"edge_id", "src", "dst", "ts", "amount_usd", "is_laundering"}


def test_admin_csv_headers(aml, tmp_path):
    files = export_admin_csv(aml[0].head(100), tmp_path)
    rel = pd.read_csv(files["transfers"])
    assert ":START_ID(Account)" in rel and ":END_ID(Account)" in rel and ":TYPE" in rel
    assert "id:ID(Account)" in pd.read_csv(files["accounts"])


def test_aura_sample_keeps_all_laundering(aml):
    edges = aml[0]
    s = sample_for_aura(edges, max_edges=3_000)
    assert len(s) <= 3_000
    assert s["is_laundering"].sum() == edges["is_laundering"].sum()


def test_queries_are_parameterised():
    d = FakeDriver(rows=[{"fan_out": 3, "out_usd": 1.0, "fan_in": 1, "in_usd": 2.0}])
    q = GraphQueries(d)
    assert q.fan("1_A")["fan_out"] == 3
    q.cycles("1_A", max_len=99)
    query, params = d.log[-1]
    assert "*2..10" in query and params["account"] == "1_A"
