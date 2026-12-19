"""Source, cleaning and storage contracts. No network or existing artifacts required."""

import sqlite3
from contextlib import closing
from hashlib import sha256
from io import BytesIO

import pandas as pd
import pytest

from pointsahead import sources
from pointsahead.data import clean_games, load_source, read_games, write_games


def appearance(day=1, **changes):
    row = {
        "player_id": "007", "game_id": f"000{day}", "game_date": f"2023-11-{day:02d}",
        "season": "2023-24", "player_name": "Alex Example", "team": "SEA",
        "minutes": "12:30", "pts": "14",
    }
    return {**row, **changes}


def test_csv_roundtrip_keeps_zeroes_and_counts_each_exclusion_once(tmp_path):
    raw = pd.DataFrame([
        appearance(2, pts="0", minutes="1:03"),
        appearance(1),
        appearance(1, minutes=12.5),  # exact duplicate once minutes are normalized
        appearance(3, minutes="DNP", pts=""),
        appearance(4, minutes="0:00", pts=0),
        appearance(5, pts=""),
        appearance(6, team="  "),
        appearance(7, minutes="0", pts=1),
        appearance(8, minutes="9:60"),
        appearance(9, game_date="2023-02-30"),
    ])
    path = tmp_path / "games.csv"
    raw.to_csv(path, index=False)
    imported, metadata = load_source("csv", tmp_path, path)
    assert metadata["files"][0]["sha256"] == sha256(path.read_bytes()).hexdigest()
    games, audit = clean_games(imported)
    assert audit == {
        "raw_rows": 10, "missing_rows": 2, "dnp_rows": 2, "invalid_rows": 3,
        "duplicate_rows": 1, "clean_rows": 2, "players": 1, "games": 2,
        "start": "2023-11-01", "end": "2023-11-02",
    }
    assert games.player_id.tolist() == ["007", "007"]
    assert games.game_id.tolist() == ["0001", "0002"]
    assert games.minutes.tolist() == pytest.approx([12.5, 1.05])
    assert games.pts.tolist() == [14, 0]


@pytest.mark.parametrize("changes", [
    {"minutes": -2}, {"minutes": 2500}, {"minutes": "bad"},
    {"pts": 1.5}, {"pts": -1}, {"pts": "inf"}, {"pts": None},
    {"season": "2020-21"}, {"season": "2023-25"},
    {"game_date": "not a date"}, {"game_date": None}, {"player_id": " "},
])
def test_bad_inputs_cannot_silently_become_valid(changes):
    with pytest.raises(ValueError, match="No valid appearances"):
        clean_games(pd.DataFrame([appearance(**changes)]))


@pytest.mark.parametrize(("other", "message"), [
    (appearance(1, pts=21), "Conflicting player-game"),
    (appearance(1, game_id="0009"), "Ambiguous player-date"),
    (appearance(2, player_id="008", game_id="0001"), "inconsistent game dates"),
    (appearance(1, player_id="008", season="2022-23"), "inconsistent game dates"),
])
def test_ambiguous_histories_raise_instead_of_picking_a_winner(other, message):
    with pytest.raises(ValueError, match=message):
        clean_games(pd.DataFrame([appearance(), other]))


def test_invalid_source_and_missing_columns_have_actionable_errors(tmp_path):
    with pytest.raises(ValueError, match="minutes, pts"):
        clean_games(pd.DataFrame([appearance()]).drop(columns=["minutes", "pts"]))
    with pytest.raises(ValueError, match="readable local CSV"):
        load_source("csv", tmp_path)
    with pytest.raises(ValueError, match="nba, csv or demo"):
        load_source("unknown", tmp_path)
    path = tmp_path / "blank.csv"
    path.write_text("")
    with pytest.raises(ValueError, match="UTF-8 CSV"):
        load_source("csv", tmp_path, path)


def test_csv_rejects_extra_fields_that_pandas_would_treat_as_an_index(tmp_path):
    path = tmp_path / "games.csv"
    raw = pd.DataFrame([appearance()]).to_csv(index=False)
    header, row = raw.splitlines()
    path.write_text(f"{header}\nunexpected,{row}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="more fields than the header"):
        load_source("csv", tmp_path, path)


def test_sqlite_replacement_is_idempotent_and_rolls_back_on_failure(tmp_path):
    raw = pd.DataFrame([appearance(2, team="BAY"), appearance(1, player_name="O'Neil")])
    games, _ = clean_games(raw)
    db = tmp_path / "nba" / "games.sqlite"
    write_games(db, games)
    write_games(db, games)
    pd.testing.assert_frame_equal(games, read_games(db))
    with closing(sqlite3.connect(db)) as conn:
        assert "player_history" in [row[1] for row in conn.execute("PRAGMA index_list(games)")]
        result = conn.execute(
            "SELECT team FROM games WHERE player_id=? AND season=? ORDER BY game_date",
            ("007", "2023-24"),
        )
        assert result.fetchall() == [("SEA",), ("BAY",)]
    with pytest.raises(sqlite3.IntegrityError):
        write_games(db, pd.concat([games, games]))
    pd.testing.assert_frame_equal(games, read_games(db))
    write_games(db, games.iloc[:1])
    assert read_games(db).game_id.tolist() == ["0001"]


def test_demo_is_deterministic_and_offline(tmp_path):
    first, info = load_source("demo", tmp_path)
    second, _ = load_source("demo", tmp_path)
    pd.testing.assert_frame_equal(first, second)
    assert "synthetic" in info["label"].lower()
    games, _ = clean_games(first)
    assert games.player_id.nunique() == 8
    assert games.season.nunique() == 3
    assert games.groupby(["player_id", "season"]).size().min() == 36


def test_pinned_download_checks_digest_before_decode_and_on_every_cache_hit(tmp_path, monkeypatch):
    # Isolate one holdout download from the two fixed fitting seasons.
    monkeypatch.setattr(sources, "FIT_SEASONS", ())
    payload = pd.DataFrame([appearance()]).to_parquet(index=False)
    digest = sha256(payload).hexdigest()
    monkeypatch.setattr(sources, "DIGESTS", {"2023-24": digest})
    urls = []

    def fake_urlopen(url, **kwargs):
        urls.append(url)
        assert kwargs["timeout"] > 0
        return BytesIO(payload)

    monkeypatch.setattr(sources, "urlopen", fake_urlopen)
    games, info = load_source("nba", tmp_path)
    cached, cached_info = load_source("nba", tmp_path)
    pd.testing.assert_frame_equal(games, cached)
    assert urls == [f"{sources.BASE}/resolve/{sources.REVISION}/game_logs/game_logs_2023-24.parquet"]
    assert info == cached_info
    assert info["files"][0]["sha256"] == digest
    (tmp_path / "game_logs_2023-24.parquet").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_source("nba", tmp_path)
    assert len(urls) == 1


def test_download_failure_does_not_switch_modes_or_cache_invalid_bytes(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(sources, "urlopen", fail)
    with pytest.raises(ValueError, match="offline demo"):
        load_source("nba", tmp_path)
    monkeypatch.setattr(sources, "urlopen", lambda *args, **kwargs: BytesIO(b"partial"))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_source("nba", tmp_path)
    assert not list(tmp_path.iterdir())
