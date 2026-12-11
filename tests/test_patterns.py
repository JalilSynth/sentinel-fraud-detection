from sentinel.graph.patterns import explain_account
from sentinel.graph.viz import render_subgraph


def _first(patterns, name):
    return patterns[patterns["pattern"] == name].sort_values("edge_id").iloc[0]


def test_finds_injected_cycle(aml):
    edges, patterns = aml
    row = _first(patterns, "CYCLE")
    attempt = set(patterns.loc[patterns["attempt_id"] == row["attempt_id"], "edge_id"])
    res = explain_account(edges, str(row["src"]), around_ts=int(row["ts"]))
    cycles = [f for f in res["findings"] if f["pattern"] == "CYCLE"]
    assert cycles, res["findings"]
    assert set(cycles[0]["edge_ids"]) <= attempt | set(res["subgraph"]["edge_id"])
    assert any(set(c["edge_ids"]) == attempt for c in cycles)


def test_finds_scatter_gather_and_fan_out(aml):
    edges, patterns = aml
    sg = _first(patterns, "SCATTER-GATHER")
    found = {
        f["pattern"] for f in explain_account(edges, str(sg["src"]), int(sg["ts"]))["findings"]
    }
    assert "SCATTER-GATHER" in found
    fo = (
        patterns[patterns["pattern"] == "FAN-OUT"]
        .groupby("attempt_id")
        .filter(lambda g: g["dst"].nunique() >= 6)
    )
    if len(fo):
        r = fo.iloc[0]
        found = {
            f["pattern"] for f in explain_account(edges, str(r["src"]), int(r["ts"]))["findings"]
        }
        assert "FAN-OUT" in found


def test_html_render(aml):
    edges, patterns = aml
    row = _first(patterns, "CYCLE")
    res = explain_account(edges, str(row["src"]), around_ts=int(row["ts"]))
    html = render_subgraph(res["subgraph"], str(row["src"]), res["findings"])
    assert html.startswith("<!DOCTYPE html>") and "<svg" in html and "CYCLE" in html
