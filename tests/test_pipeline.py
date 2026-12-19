"""End-to-end checks in empty directories, with no calls to the network."""

import json

import pandas as pd
import pytest

from pointsahead.artifacts import load_run
from pointsahead.pipeline import build
from pointsahead.sources import load_source


def test_custom_csv_and_failed_replacement(tmp_path):
    raw, _ = load_source("demo", tmp_path)
    path, root = tmp_path / "input.csv", tmp_path / "run"
    raw.sample(frac=1, random_state=21).to_csv(path, index=False)
    report = build("csv", root, csv_path=path)
    restored, history, results = load_run(root)
    assert restored == report
    assert results.data_mode.unique().tolist() == ["Local CSV"]
    assert len(history) == report["test"]["appearances"]
    assert len(results) == report["test"]["n"]
    assert len(results) * 3 == report["eligible_rows"]
    assert report["training_cutoff"] < report["test"]["start"]
    raw[raw.season != "2022-23"].to_csv(path, index=False)
    with pytest.raises(ValueError, match="three seasons"):
        build("csv", root, csv_path=path)
    assert load_run(root)[0] == report


def test_repeatable_demo_and_invalid_reports(tmp_path):
    root = tmp_path / "run"
    report = build("demo", root)
    _, history, rows = load_run(root)
    build("demo", root)
    repeated, other_history, other_rows = load_run(root)
    assert report["test"] == repeated["test"]
    pd.testing.assert_frame_equal(history, other_history)
    pd.testing.assert_frame_equal(rows, other_rows)
    assert rows.data_mode.eq("Synthetic demo").all()
    for field in ("players", "scored_games", "first_scored_date", "last_scored_date", "end"):
        broken = {**repeated, "test": dict(repeated["test"])}
        del broken["test"][field]
        (root / "report.json").write_text(json.dumps(broken))
        with pytest.raises(ValueError, match="metadata"):
            load_run(root)
    broken = {**repeated, "test": {**repeated["test"], "scored_games": 0}}
    (root / "report.json").write_text(json.dumps(broken))
    with pytest.raises(ValueError, match="metadata does not match"):
        load_run(root)
    repeated["test"]["mae"]["linear"] += 1
    (root / "report.json").write_text(json.dumps(repeated))
    with pytest.raises(ValueError, match="disagree"):
        load_run(root)
    repeated["code_id"] = "older-version"
    (root / "report.json").write_text(json.dumps(repeated))
    with pytest.raises(ValueError, match="code has changed"):
        load_run(root)
