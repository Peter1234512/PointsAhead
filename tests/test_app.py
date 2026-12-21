"""Offline interactions against synthetic and published NBA snapshots."""

import json
from pathlib import Path
from shutil import copytree

import pytest
from streamlit.testing.v1 import AppTest

from pointsahead.artifacts import load_run
from pointsahead.pipeline import build
from pointsahead.public_season import load_public_season
from pointsahead.ui import verdict

APP = Path(__file__).resolve().parents[1] / "app.py"


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    root = tmp_path_factory.mktemp("dashboard") / "demo"
    build("demo", root)
    return root


@pytest.fixture
def app(monkeypatch, demo):
    monkeypatch.setenv("POINTSAHEAD_RUN", str(demo))
    page = AppTest.from_file(str(APP), default_timeout=15).run()
    assert not page.exception and not page.error
    return page


def test_player_game_and_errors(app, demo):
    report, history, predictions = load_run(demo)
    headline = app.markdown[0].value
    assert "Synthetic demo" in headline
    assert all(f"{mae:.3f}" in headline for mae in report["test"]["mae"].values())
    player = app.selectbox(key="player")
    chosen = next(name for name in player.options if name != player.value)
    player.select(chosen).run()
    app.selectbox(key="method").select("Random forest").run()
    app.selectbox(key="inspect").select_index(2).run()
    assert not app.exception and not app.error
    scores = predictions[predictions.player_name == chosen].sort_values("game_date")
    game = scores.iloc[-3]
    preceding = history[(history.player_name == chosen) &
                        (history.game_date < game.game_date)].tail(5)
    assert any(str(game.game_id) in item.value for item in app.caption)
    replay = app.tabs[0]
    text = " ".join(item.value for item in replay.markdown)
    for date in preceding.game_date:
        assert date.strftime("%b %d") in text
    assert f"{preceding.pts.mean():.1f}" in text
    assert f"{game.forest:.2f}" in text
    assert f"{game.forest_error:.2f}" in text
    table = app.dataframe[0].value
    assert table["Absolute error"].is_monotonic_decreasing
    assert len(table) == len(scores)
    assert table["Absolute error"].mean() == pytest.approx(scores.forest_error.mean())


def test_range_and_as_of(app, demo):
    _, history, predictions = load_run(demo)
    name = app.selectbox(key="player").value
    games = history[history.player_name == name].sort_values("game_date")
    first_evaluated = predictions[predictions.player_name == name].sort_values("game_date").iloc[0]
    early = games.game_date.iloc[0].date()
    app.date_input(key="range").set_value((early, early)).run()
    app.date_input(key="as_of").set_value(early).run()
    assert not app.exception
    assert any("No evaluated appearances" in item.value for item in app.info)
    assert any("Five completed appearances" in item.value for item in app.info)
    assert not app.dataframe
    app.date_input(key="as_of").set_value(games.game_date.iloc[4].date()).run()
    assert not app.exception
    assert any(f"{first_evaluated.linear:.2f} pts" in item.value for item in app.tabs[1].markdown)
    date = first_evaluated.game_date.date()
    app.date_input(key="range").set_value((date, date)).run()
    assert not app.exception
    assert len(app.dataframe[0].value) == 1
    assert len(app.selectbox(key="inspect").options) == 1


def test_missing_run_explains_recovery(tmp_path, monkeypatch):
    monkeypatch.setenv("POINTSAHEAD_RUN", str(tmp_path / "absent"))
    page = AppTest.from_file(str(APP), default_timeout=15).run()
    assert not page.exception
    assert "missing" in page.error[0].value
    assert "python -m pointsahead demo" in page.code[-1].value
    assert not page.selectbox


def test_clean_cloud_checkout_shows_full_roster_and_optional_demo(tmp_path, monkeypatch):
    monkeypatch.delenv("POINTSAHEAD_RUN", raising=False)
    monkeypatch.setattr("pointsahead.snapshots.DEFAULT_RUN", tmp_path / "nba")
    page = AppTest.from_file(str(APP), default_timeout=15).run()
    assert not page.exception and not page.error
    season = load_public_season()
    roster = page.selectbox(key="nba_player")
    assert len(roster.options) == season["test"]["all_players"] > 400
    assert roster.value == "Stephen Curry"
    curry = next(p for p in season["players"] if p["name"] == roster.value)
    table = page.dataframe[0].value
    assert len(table) == curry["appearances"]
    assert table["Linear regression"].count() == curry["appearances"] - 5
    assert table["Box score"].iloc[0].endswith(f"/{curry['games'][-1]['game_id']}/box-score")
    chart = json.loads(page.get("vega_lite_chart")[0].proto.spec)
    assert chart["encoding"]["x"]["scale"]["type"] == "utc"
    for n in (1, 5, 6):
        player = next(p for p in season["players"] if p["appearances"] == n)
        roster.select(player["name"]).run()
        assert not page.exception and not page.error
        assert len(page.dataframe[0].value) == n
        assert page.dataframe[0].value["Linear regression"].count() == max(n - 5, 0)
        assert bool(page.info) == (n < 5)
    page.radio(key="dataset").set_value("Synthetic demo").run()
    assert any("Synthetic demo" in item.value for item in page.info)
    assert "2026-27" in page.markdown[0].value
    assert any("Fictional season-to-date snapshot through 2026-12-19" in item.value for item in page.caption)
    assert any(item.label == "Demo refresh · +2 fictional games" for item in page.expander)
    assert page.selectbox(key="inspect").value.startswith("Dec 19, 2026")
    assert len(page.selectbox(key="player").options) == 8


def test_public_player_summaries_reconcile_with_overall_season():
    season = load_public_season()
    players, test = season["players"], season["test"]
    assert len({p["id"] for p in players}) == test["all_players"]
    assert sum(p["appearances"] for p in players) == test["appearances"]
    assert len({g["game_id"] for p in players for g in p["games"]}) == test["games"]
    scored = [p for p in players if p["mae"] is not None]
    assert len(scored) == test["players"]
    assert sum(p["appearances"] - 5 for p in scored) == test["n"]
    for m in ("baseline", "linear", "forest"):
        error_sum = sum((p["appearances"] - 5) * p["mae"][m] for p in scored)
        assert error_sum / test["n"] == pytest.approx(test["mae"][m])
    for p in players:
        assert len(p["games"]) == p["appearances"]
        assert (p["next"] is not None) == (p["appearances"] >= 5)
        for i, g in enumerate(p["games"]):
            assert set(g) == {"game_date", "game_id", "baseline", "linear", "forest"}
            assert all((g[m] is not None) == (i >= 5) for m in ("baseline", "linear", "forest"))


def test_verdict_allows_a_baseline_win_or_tie():
    assert "beats both" in verdict({"baseline": 2, "linear": 3, "forest": 4})
    assert "tie" in verdict({"baseline": 3, "linear": 2, "forest": 2})


def test_stale_snapshot_does_not_reuse_cached_scores(tmp_path, monkeypatch, demo):
    root = copytree(demo, tmp_path / "stale")
    monkeypatch.setenv("POINTSAHEAD_RUN", str(root))
    page = AppTest.from_file(str(APP), default_timeout=15).run()
    assert page.selectbox and not page.error
    # Mimic an interrupted rebuild after the first successful display.
    (root / "predictions.parquet").write_bytes(b"partial file")
    page.run()
    assert not page.exception
    assert "out of date" in page.error[0].value
    assert "predictions.parquet" in page.text[0].value
    assert not page.selectbox and not page.dataframe
