"""End-to-end refresh exercises with invented seasons and an in-memory provider."""

from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import sys

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from pointsahead import provider, refresh as runner
from pointsahead.__main__ import main
from pointsahead.artifacts import digest, load_run
from pointsahead.pipeline import NBA_OUTPUTS
from pointsahead.sources import COLUMNS, FIT_SEASONS, SEASON_TO_DATE, SNAPSHOT_REVISION, load_source

A, B, C = ("a" * 40, "b" * 40, "c" * 40)


def sample(days=6):
    return pd.DataFrame([
        (f"{team}-{i}", f"00226{day * 15 + team // 2 + 1:05}", f"2026-12-{13 + day}",
         SEASON_TO_DATE, f"Player {team}-{i}", f"T{team}", 40.0, 15 + day + team % 2)
        for day in range(days) for team in range(30) for i in range(6)
    ], columns=COLUMNS)


@pytest.fixture
def publish(monkeypatch, tmp_path):
    class Today(date):
        @classmethod
        def today(cls):
            return date(2026, 12, 20)

    monkeypatch.setattr(runner, "date", Today)
    demo, _ = load_source("demo", tmp_path)
    reference = pd.concat([demo[demo.season.isin(FIT_SEASONS)], sample()], ignore_index=True)

    # Substitute only the fixed historical inputs and their full-scale coverage audit.
    def reference_source(mode, cache, *, test_season):
        assert mode == "nba" and test_season == SEASON_TO_DATE
        return reference.copy(), {"mode": "nba", "label": "Synthetic test", "season_to_date": True,
                                  "files": [{}]}

    monkeypatch.setattr(runner, "load_source", reference_source)
    monkeypatch.setattr(runner, "audit_nba", lambda games, season: {})
    replies = {}
    monkeypatch.setattr(provider, "_read", lambda url, size=None: replies[url])

    def offer(revision, data, *, corrupt=False, extra_size=0):
        body = data if isinstance(data, bytes) else data.to_parquet(index=False)
        size = len(body) + extra_size
        tree = [{"type": "file", "path": provider.PATH, "size": size,
                 "lfs": {"oid": sha256(body).hexdigest(), "size": size}}]
        replies[provider.API] = json.dumps({"sha": revision}).encode()
        replies[f"{provider.API}/tree/{revision}/game_logs"] = json.dumps(tree).encode()
        replies[f"{provider.BASE}/resolve/{revision}/{provider.PATH}"] = b"x" * len(body) if corrupt else body
        return body

    return offer


def fingerprints(root):
    return {p.relative_to(root): digest(p) for p in root.rglob("*") if p.is_file()}


def test_expansion_corrections_and_stale_rollback(publish, tmp_path):
    archive = tmp_path / "archive"
    raw = publish(A, sample())
    first, report, reused = runner.refresh(archive)
    assert first == archive / A and not reused and (first / provider.NAME).read_bytes() == raw
    assert report["refresh"]["status"] == "unchanged"
    original = fingerprints(first)
    publish(B, sample(7))
    second, expanded, _ = runner.refresh(archive)
    assert expanded["refresh"]["status"] == "expanded"
    assert expanded["refresh"]["cutoff"] == "2026-12-19"
    assert expanded["refresh"]["vs_previous"]["revision"] == A
    assert expanded["refresh"]["vs_previous"]["delta"] == {
        "games": 15, "appearances": 180, "players": 0, "scored": 180, "scored_players": 0,
    }
    for key in ("train", "validation", "features", "settings", "training_cutoff"):
        assert report[key] == expanded[key]
    initial = load_run(first)[2]
    later = load_run(second)[2]
    pd.testing.assert_frame_equal(initial, later[later.game_date <= "2026-12-18"].reset_index(drop=True))
    assert fingerprints(first) == original

    # A provider rollback must fail even when that older revision is cached.
    publish(A, sample())
    with pytest.raises(ValueError, match="Stale"):
        runner.refresh(archive)
    assert runner.refresh(archive, revision=A) == (first, report, True)
    revised = sample(7)
    revised.loc[0, "pts"] += 1
    publish(C, revised)
    _, update, _ = runner.refresh(archive)
    assert update["refresh"]["status"] == "revised"
    assert update["refresh"]["vs_previous"]["corrected_appearances"] == 1
    assert update["refresh"]["vs_previous"]["delta"]["games"] == 0
    assert update["refresh"]["vs_december_18"]["delta"]["games"] == 15


def test_bad_candidates_leave_latest_untouched(publish, tmp_path, monkeypatch):
    publish(A, sample(7))
    runner.refresh(tmp_path)
    original = fingerprints(tmp_path)
    invalid = [
        (sample(), "Stale"), (sample(7).iloc[1:], "prior player-game"),
        (b"not parquet", "Parquet"), (sample().drop(columns="pts"), "Parquet"),
        (sample().assign(season="2025-26"), "only 2026-27"),
        (sample().assign(pts=-1), "invalid rows"),
        (pd.concat([sample(), sample().iloc[:1]]), "duplicate"),
    ]
    for data, message in invalid:
        publish(B, data)
        with pytest.raises(ValueError, match=message):
            runner.refresh(tmp_path)
    publish(B, sample(8), corrupt=True)
    with pytest.raises(ValueError, match="SHA-256"):
        runner.refresh(tmp_path)
    publish(A, sample(7), extra_size=1)
    with pytest.raises(ValueError, match="metadata disagrees"):
        runner.refresh(tmp_path)

    def interrupted(*args):
        raise OSError("interrupted build")

    publish(B, sample(8))
    monkeypatch.setattr(runner, "save_run", interrupted)
    with pytest.raises(OSError, match="interrupted build"):
        runner.refresh(tmp_path)
    assert fingerprints(tmp_path) == original and list(tmp_path.iterdir()) == [tmp_path / A]


def test_repeat_build_and_offline_verification(publish, tmp_path, monkeypatch):
    raw = publish(A, sample(7))
    root, report, _ = runner.refresh(tmp_path / "one")
    original = fingerprints(root)
    assert runner.refresh(tmp_path / "one") == (root, report, True)
    other, repeated, _ = runner.refresh(tmp_path / "two", revision=A)
    assert report["test"] == repeated["test"] and report["refresh"] == repeated["refresh"]
    for left, right in zip(load_run(root)[1:], load_run(other)[1:], strict=True):
        pd.testing.assert_frame_equal(left, right, check_exact=True)

    monkeypatch.setattr(provider, "_read", lambda *a: pytest.fail("Unexpected network access"))
    assert runner.refresh(root.parent, revision=A) == (root, report, True)
    assert fingerprints(root) == original
    (root / provider.NAME).write_bytes(b"x" * len(raw))
    with pytest.raises(ValueError, match="SHA-256"):
        runner.refresh(root.parent, revision=A)


def test_reject_conflicting_reference_and_damaged_staged_file(publish, tmp_path, monkeypatch):
    publish(SNAPSHOT_REVISION, sample())
    with pytest.raises(ValueError, match="pinned December 18"):
        runner.refresh(tmp_path)
    save = runner.save_run

    def damage_file(staged, *args):
        save(staged, *args)
        (staged / provider.NAME).write_bytes(b"truncated")

    monkeypatch.setattr(runner, "save_run", damage_file)
    publish(A, sample())
    with pytest.raises(ValueError, match="Size mismatch"):
        runner.refresh(tmp_path)
    assert not list(tmp_path.iterdir())


def test_reserved_paths_and_cli_modes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(provider, "_read", lambda *a: pytest.fail("Unexpected network access"))
    for root in NBA_OUTPUTS.values():
        with pytest.raises(ValueError, match="outside"):
            runner.refresh(root / "nested")
        with pytest.raises(ValueError, match="outside"):
            runner.refresh(cache=root)
    saved = tmp_path / "archive" / A
    saved.mkdir(parents=True)
    (saved / "report.json").write_text("{}")
    with pytest.raises(ValueError, match="archived"):
        runner.refresh(saved)
    for args in (["demo", "--output", str(saved)], ["nba", "--revision", A],
                 ["refresh", "--test-season", "2025-26"], ["refresh", "--revision", "main"]):
        monkeypatch.setattr(sys, "argv", ["pointsahead", *args])
        with pytest.raises(SystemExit) as error:
            main()
        assert error.value.code != 0
    assert list(saved.iterdir()) == [saved / "report.json"]


def test_cli_and_dashboard_show_saved_coverage(publish, tmp_path, monkeypatch, capsys):
    candidate = sample(7)
    candidate.loc[0, "minutes"] -= 1
    publish(A, candidate)
    monkeypatch.setattr(sys, "argv", ["pointsahead", "refresh", "--output", str(tmp_path)])
    main()
    output = capsys.readouterr().out
    assert A in output and "through 2026-12-19" in output
    assert "+15 games" in output and "+180 appearances" in output and "-60s" in output
    monkeypatch.setenv("POINTSAHEAD_RUN", str(tmp_path / A))
    page = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=15).run()
    assert not page.exception and not page.error
    assert "2026-12-19" in page.info[0].value and "+15 games" in page.expander[0].label
    assert page.expander[0].dataframe[0].value["Difference (s)"].tolist() == [-60]


def with_box_scores(frame):
    """Invent internally consistent box scores: points equal 2 × FGM + 3PM + FTM."""
    free_throws = 2 + frame.pts.mod(2).eq(0).astype(int)
    field_goals = (frame.pts - 1 - free_throws) // 2
    return frame.assign(
        opponent="OPP", home=frame.index % 2 == 0, reb=5, oreb=1, dreb=4, ast=3, stl=1, blk=0,
        tov=2, pf=3, fgm=field_goals, fga=field_goals + 3, fg3m=1, fg3a=3, ftm=free_throws,
        fta=free_throws + 1, plus_minus=frame.index % 7 - 3,
    )


def test_public_export_carries_every_box_score(publish, tmp_path):
    from pointsahead.public_season import GAME_FIELDS, STATS, summarize

    frame = with_box_scores(sample(7))
    publish(A, frame)
    root, report, _ = runner.refresh(tmp_path)
    season = summarize(root)
    assert season["revision"] == A and season["stats"] == list(STATS)
    assert season["refresh"] == {"status": "expanded", "cutoff": "2026-12-19"}
    exported = pd.DataFrame([{"player_id": p["id"], **g} for p in season["players"] for g in p["games"]])
    assert len(exported) == len(frame) == season["test"]["appearances"]
    assert list(exported.columns[1:]) == list(GAME_FIELDS)
    expected = frame.assign(seconds=(frame.minutes * 60).round().astype(int))
    keys = ["player_id", "game_id"]
    merged = exported.merge(expected, on=keys, suffixes=("", "_raw"), validate="one_to_one")
    assert len(merged) == len(frame)
    for column in ("team", "opponent", "home", "seconds", *STATS):
        assert merged[column].tolist() == merged[f"{column}_raw"].tolist(), column
    predictions = load_run(root)[2]
    scored = merged.merge(predictions[[*keys, "linear"]], on=keys, suffixes=("", "_saved"))
    assert len(scored) == report["test"]["n"] and (scored.linear == scored.linear_saved).all()

    inconsistent = frame.assign(fgm=frame.fga + 1)
    publish(B, inconsistent.assign(pts=frame.pts))
    later, _, _ = runner.refresh(tmp_path, revision=B)
    with pytest.raises(ValueError, match="inconsistent"):
        summarize(later)
    publish(C, sample(7))
    bare, _, _ = runner.refresh(tmp_path, revision=C)
    with pytest.raises(ValueError, match="box-score columns"):
        summarize(bare)
    (root / provider.NAME).unlink()
    with pytest.raises(ValueError, match="accepted refresh archive"):
        summarize(root)
