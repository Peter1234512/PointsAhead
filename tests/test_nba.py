"""Offline source selection, schedule checks and replication output isolation."""

from hashlib import sha256
from pathlib import Path
import sys

import pandas as pd
import pytest

from pointsahead import __main__, modeling, nba, sources
from pointsahead.data import clean_games
from pointsahead.nba import audit_nba, clock_minutes
from pointsahead.pipeline import build


def test_pinned_holdouts_never_load_each_other(tmp_path, monkeypatch):
    original, _ = sources.load_source("demo", tmp_path)
    later = original[original.season == "2023-24"].copy()
    later["season"] = "2025-26"
    later["game_date"] = later.game_date.str.replace("2023-", "2025-").str.replace("2024-", "2026-")
    later["game_id"] = later.game_id.str.replace("2023-24", "2025-26")
    current = later.assign(
        season="2026-27",
        game_date=(pd.to_datetime(later.game_date) + pd.DateOffset(years=1)).dt.strftime("%Y-%m-%d"),
        game_id=later.game_id.str.replace("2025-26", "2026-27"),
    )
    all_rows = pd.concat([original, later, current])
    digests = {}
    for season, rows in all_rows.groupby("season"):
        payload = rows.to_parquet(index=False)
        (tmp_path / f"game_logs_{season}.parquet").write_bytes(payload)
        digests[season] = sha256(payload).hexdigest()
    monkeypatch.setattr(sources, "DIGESTS", digests)

    def offline(*args, **kwargs):
        pytest.fail("An offline cache hit should not use the network.")

    monkeypatch.setattr(sources, "urlopen", offline)
    for selected in (None, "2025-26", "2026-27"):
        raw, source = sources.load_source("nba", tmp_path, test_season=selected)
        expected = ["2021-22", "2022-23", selected or "2023-24"]
        assert raw.season.unique().tolist() == expected
        assert [file["sha256"] for file in source["files"]] == [digests[s] for s in expected]
        snapshot = selected == "2026-27"
        assert source["season_to_date"] is snapshot
        revisions = [sources.REVISION] * 2 + [sources.SNAPSHOT_REVISION if snapshot else sources.REVISION]
        assert [file["revision"] for file in source["files"]] == revisions
        assert all(revision in file["url"] for file, revision in zip(source["files"], revisions, strict=True))
    (tmp_path / "game_logs_2025-26.parquet").write_bytes(b"broken")
    with pytest.raises(ValueError, match="SHA-256"):
        sources.load_source("nba", tmp_path, test_season="2025-26")
    assert sources.load_source("nba", tmp_path)[0].season.nunique() == 3


def test_season_option_and_output_protection(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="separate output"):
        build("nba", Path("runs/nba"), test_season="2025-26")
    with pytest.raises(ValueError, match="separate output"):
        build("nba", Path("runs/nba-2025-26"), test_season="2026-27")
    for mode, season in [("demo", "2025-26"), ("csv", "2025-26"), ("nba", "2024-25")]:
        with pytest.raises(ValueError, match="test season"):
            sources.load_source(mode, tmp_path, test_season=season)

    class Called(Exception):
        pass

    def capture(mode, root, **kwargs):
        raise Called(mode, root, kwargs["test_season"])

    monkeypatch.setattr(__main__, "build", capture)
    for args, folder, season in [
        (["nba"], "nba", None),
        (["nba", "--test-season", "2025-26"], "nba-2025-26", "2025-26"),
        (["nba", "--test-season", "2026-27"], "nba-2026-27", "2026-27"),
        (["demo"], "demo", None),
        (["csv", "--csv", "games.csv"], "csv", None),
    ]:
        monkeypatch.setattr(sys, "argv", ["pointsahead", *args])
        with pytest.raises(Called) as call:
            __main__.main()
        assert call.value.args == (args[0], Path("runs") / folder, season)


def test_coverage_rejects_wrong_split_and_an_incomplete_schedule(tmp_path):
    demo, _ = sources.load_source("demo", tmp_path)
    games, _ = clean_games(demo)
    with pytest.raises(ValueError, match="Expected only NBA seasons"):
        audit_nba(games, "2025-26")
    with pytest.raises(ValueError, match="coverage in 2021-22"):
        audit_nba(games, "2023-24")


def test_coverage_accepts_partial_schedule_and_rejects_missing_team(monkeypatch):
    season, day = "2026-27", "2026-10-20"
    monkeypatch.setattr(nba, "FIT_SEASONS", ())
    monkeypatch.setitem(nba.EXPECTED, season, (30, day, day, 15))
    rows = pd.DataFrame({
        "season": season, "game_date": pd.Timestamp(day), "pts": 0, "minutes": 24.0,
        "team": [f"team-{n}" for n in range(30)],
        "game_id": [f"00226{n // 2:05d}" for n in range(30)],
    })
    audit = audit_nba(rows, season)[season]
    assert audit["games"] == 15
    assert audit["games_per_team"] == audit["max_games_per_team"] == 1
    with pytest.raises(ValueError, match="Unexpected NBA coverage"):
        audit_nba(rows.iloc[:-1], season)


def test_minutes_check_reuses_fits_and_preserves_primary_predictions(tmp_path, monkeypatch):
    raw, _ = sources.load_source("demo", tmp_path)
    games, _ = clean_games(raw)
    last = games.season == "2023-24"
    games.loc[last, "season"] = "2025-26"
    games.loc[last, "game_date"] += pd.DateOffset(years=2)
    games.loc[last, "minutes"] += .30
    standard, history, rows = modeling.evaluate(games)
    fits = []
    real_fit = modeling.fit

    def count_fit(train):
        fits.append(set(train.season))
        return real_fit(train)

    monkeypatch.setattr(modeling, "fit", count_fit)
    diagnostic, checked_history, checked_rows = modeling.evaluate(games, check_clock=True)
    assert fits == [{"2021-22"}, {"2021-22", "2022-23"}]
    pd.testing.assert_frame_equal(history, checked_history)
    pd.testing.assert_frame_equal(rows, checked_rows)
    alt = diagnostic["test"].pop("clock_minutes_check")
    assert diagnostic == standard
    assert alt["mae"]["baseline"] == standard["test"]["mae"]["baseline"]
    assert alt["mae"]["linear"] != standard["test"]["mae"]["linear"]
    assert clock_minutes(pd.Series([1.30, 12.60, 17.00])).tolist() == [1.5, 13.0, 17.0]
    with pytest.raises(ValueError, match="precision or seconds"):
        clock_minutes(pd.Series([12.61]))
