"""Offline interactions against synthetic and published NBA snapshots."""

import json
from pathlib import Path
from shutil import copytree

import pytest
from streamlit.testing.v1 import AppTest

from pointsahead.artifacts import load_run
from pointsahead.pipeline import build
from pointsahead.public_season import GAME_FIELDS, STATS, load_public_season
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


@pytest.fixture
def cloud(tmp_path, monkeypatch):
    monkeypatch.delenv("POINTSAHEAD_RUN", raising=False)
    monkeypatch.setattr("pointsahead.snapshots.DEFAULT_RUN", tmp_path / "nba")
    page = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not page.exception and not page.error
    return page


def test_clean_cloud_checkout_shows_full_roster_and_optional_demo(cloud):
    page, season = cloud, load_public_season()
    roster = page.selectbox(key="nba_player")
    assert len(roster.options) == season["test"]["all_players"] > 400
    assert roster.value == "Stephen Curry"
    curry = next(p for p in season["players"] if p["name"] == roster.value)
    splits, log = (frame.value for frame in page.dataframe)
    assert splits.Split.tolist() == ["Season", "Last 10", "Last 5", "Home", "Away"]
    season_line = splits.iloc[0]
    assert season_line.GP == curry["appearances"]
    assert season_line.PTS == pytest.approx(curry["points_per_game"])
    assert season_line.MIN == pytest.approx(curry["minutes_per_game"])
    assert f"{curry['points_per_game']:.1f}" in " ".join(item.value for item in page.markdown)
    assert len(log) == curry["appearances"]
    assert log.PTS.tolist() == [g["pts"] for g in reversed(curry["games"])]
    assert log.AST.sum() == sum(g["ast"] for g in curry["games"])
    assert log["Linear regression"].count() == curry["appearances"] - 5
    assert log["Box score"].iloc[0].endswith(f"/{curry['games'][-1]['game_id']}/box-score")
    chart = json.loads(page.get("vega_lite_chart")[0].proto.spec)
    assert all(layer["encoding"]["x"]["scale"]["type"] == "utc" for layer in chart["layer"])
    page.selectbox(key="nba_method").select("Random forest").run()
    assert not page.exception
    assert f"{curry['mae']['forest']:.2f} pts MAE" in " ".join(item.value for item in page.markdown)
    for n in (1, 5, 6):
        player = next(p for p in season["players"] if p["appearances"] == n)
        roster.select(player["name"]).run()
        assert not page.exception and not page.error
        log = page.dataframe[1].value
        assert len(log) == n and log["Linear regression"].count() == max(n - 5, 0)
        notes = [item.value for item in page.info]
        assert any("five appearances needed" in note for note in notes) == (n < 5)
        assert any("sixth appearance" in note for note in notes) == (n <= 5)
    page.radio(key="dataset").set_value("Synthetic demo").run()
    assert any("Synthetic demo" in item.value for item in page.info)
    assert "2026-27" in page.markdown[0].value
    assert any("Fictional season-to-date snapshot through 2026-12-19" in item.value for item in page.caption)
    assert any(item.label == "Demo refresh · +2 fictional games" for item in page.expander)
    assert page.selectbox(key="inspect").value.startswith("Dec 19, 2026")
    assert len(page.selectbox(key="player").options) == 8


def test_league_stats_cover_every_player(cloud):
    page, season = cloud, load_public_season()
    games = [g for p in season["players"] for g in p["games"]]
    page.radio(key="nba_view").set_value("League stats").run()
    assert not page.exception and not page.error
    table = page.dataframe[0].value
    qualified = [p for p in season["players"] if p["appearances"] >= 10]
    assert len(table) == len(qualified)
    assert table.PTS.is_monotonic_decreasing
    top = max(qualified, key=lambda p: p["points_per_game"])
    assert table.Player.iloc[0] == top["name"]
    assert any(top["name"] in item.value and "Points" in item.value for item in page.markdown)
    page.slider(key="league_min").set_value(1).run()
    table = page.dataframe[0].value
    assert len(table) == season["test"]["all_players"]
    assert (table.PTS * table.GP).sum() == pytest.approx(sum(g["pts"] for g in games))
    page.radio(key="league_mode").set_value("Totals").run()
    totals = page.dataframe[0].value
    assert totals.GP.sum() == season["test"]["appearances"] == len(games)
    for column, stat in (("PTS", "pts"), ("REB", "reb"), ("AST", "ast"), ("3PM", "fg3m"), ("TOV", "tov")):
        assert totals[column].sum() == sum(g[stat] for g in games)
    page.multiselect(key="league_teams").set_value(["GSW"]).run()
    assert set(page.dataframe[0].value.Team) == {"GSW"}
    page.text_input(key="league_query").input("curry").run()
    assert "Stephen Curry" in page.dataframe[0].value.Player.tolist()
    page.text_input(key="league_query").input("no such player").run()
    assert page.dataframe[0].value.empty
    page.slider(key="league_min").set_value(page.slider(key="league_min").max).run()
    assert not page.exception and not page.error


def test_public_player_summaries_reconcile_with_overall_season():
    season = load_public_season()
    players, test = season["players"], season["test"]
    assert season["stats"] == list(STATS)
    assert len({p["id"] for p in players}) == test["all_players"]
    assert sum(p["appearances"] for p in players) == test["appearances"]
    assert len({g["game_id"] for p in players for g in p["games"]}) == test["games"]
    assert max(g["game_date"] for p in players for g in p["games"]) == test["end"]
    scored = [p for p in players if p["mae"] is not None]
    assert len(scored) == test["players"]
    assert sum(p["appearances"] - 5 for p in scored) == test["n"]
    for m in ("baseline", "linear", "forest"):
        error_sum = sum((p["appearances"] - 5) * p["mae"][m] for p in scored)
        assert error_sum / test["n"] == pytest.approx(test["mae"][m])
    for p in players:
        assert len(p["games"]) == p["appearances"]
        assert (p["next"] is not None) == (p["appearances"] >= 5)
        assert sum(g["pts"] for g in p["games"]) / p["appearances"] == pytest.approx(p["points_per_game"])
        assert sum(g["seconds"] for g in p["games"]) / 60 / p["appearances"] == pytest.approx(
            p["minutes_per_game"])
        assert [g["game_date"] for g in p["games"]] == sorted(g["game_date"] for g in p["games"])
        for i, g in enumerate(p["games"]):
            assert list(g) == list(GAME_FIELDS)
            assert all((g[m] is not None) == (i >= 5) for m in ("baseline", "linear", "forest"))
            assert g["pts"] == 2 * g["fgm"] + g["fg3m"] + g["ftm"] and g["reb"] == g["oreb"] + g["dreb"]
        if p["mae"]:
            for m in ("baseline", "linear", "forest"):
                errors = [abs(g["pts"] - g[m]) for g in p["games"][5:]]
                assert sum(errors) / len(errors) == pytest.approx(p["mae"][m])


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
