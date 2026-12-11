import pandas as pd

from sentinel.graph.amlworld import account_id, load_amlworld, write_amlworld_csv
from sentinel.graph.synthetic import write_patterns_txt


def test_round_trip_through_kaggle_layout(aml, tmp_path):
    edges, patterns = aml
    write_amlworld_csv(edges, tmp_path / "X_Trans.csv")
    write_patterns_txt(patterns, tmp_path / "X_Patterns.txt")
    header = (tmp_path / "X_Trans.csv").read_text().splitlines()[0]
    assert header.startswith("Timestamp,From Bank,Account,To Bank,Account,")

    back = load_amlworld(tmp_path / "X_Trans.csv", tmp_path / "X_Patterns.txt")
    assert len(back) == len(edges)
    assert back["ts"].is_monotonic_increasing
    assert back["is_laundering"].sum() == edges["is_laundering"].sum()
    # every laundering transfer gets its typology back from the patterns file
    bad = back[back["is_laundering"] == 1]
    assert bad["pattern"].notna().mean() > 0.97
    assert back.loc[back["is_laundering"] == 0, "pattern"].isna().all()


def test_bank_ids_are_normalised():
    ids = account_id(pd.Series(["012", "12", "0"]), pd.Series(["A", "A", "B"]))
    assert ids.tolist() == ["12_A", "12_A", "0_B"]
