"""Checks that do not need the PBEE structure cache."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rapid.structure import parse_chains


def test_parse_chains_matches_pbee_tables():
    assert parse_chains("ABD") == ["A", "B", "D"]
    assert parse_chains("A,B") == ["A", "B"]
    assert parse_chains(["HL", "A"]) == ["HL", "A"]


def test_metadata_feature_counts():
    import json

    meta = json.loads((ROOT / "models" / "metadata.json").read_text())
    assert meta["models"]["rapid"]["n_features"] == 29
    assert meta["models"]["rapid-lite"]["n_features"] == 15
    assert meta["models"]["rapid-et"]["n_features"] == 120
    assert meta["models"]["rapid"]["hyperparameters"]["depth"] == 8
    assert meta["models"]["rapid-lite"]["hyperparameters"]["depth"] == 6
    assert meta["models"]["rapid-et"]["hyperparameters"]["n_estimators"] == 400
    assert "Q_AA" not in meta["models"]["rapid"]["columns"]
    assert "S_AA" not in meta["models"]["rapid-lite"]["columns"]
