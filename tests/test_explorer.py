"""Player and league tables computed from small invented box scores."""

import math

import pandas as pd
import pytest

from pointsahead import explorer


def game(day, pts, *, home=True, fgm=0, fga=0, fg3m=0, fg3a=0, ftm=0, fta=0, seconds=600, **extra):
    stats = dict(reb=2, oreb=1, dreb=1, ast=1, stl=0, blk=0, tov=1, pf=2, plus_minus=-1)
    stats.update(extra)
    return {"game_date": f"2026-11-{day:02}", "game_id": f"00226{day:05}", "team": "SUN",
            "opponent": "ICE", "home": home, "seconds": seconds, "pts": pts, "fgm": fgm, "fga": fga,
            "fg3m": fg3m, "fg3a": fg3a, "ftm": ftm, "fta": fta, **stats,
            "baseline": None, "linear": None, "forest": None}


def player(pid, name, games, *, team="SUN"):
    return {"id": pid, "name": name, "team": team, "appearances": len(games), "games": games,
            "next": None, "mae": None}


@pytest.fixture
def players():
    shooter = [game(1, 10, fgm=4, fga=8, fg3m=2, fg3a=4, ftm=0, fta=0, seconds=1830),
               game(2, 7, home=False, fgm=2, fga=6, fg3m=1, fg3a=5, ftm=2, fta=4, seconds=1200),
               game(3, 0, fgm=0, fga=0, seconds=60)]
    return [player("1", "Avery Finch", shooter),
            player("2", "Blair West", [game(1, 4, fgm=2, fga=3)], team="ICE"),
            player("3", "Blair West", [game(2, 6, fgm=3, fga=3), game(4, 4, fgm=2, fga=2)])]


def test_roster_labels_disambiguate_shared_names(players):
    assert list(explorer.roster(players)) == ["Avery Finch", "Blair West · 2", "Blair West · 3"]


def test_stat_lines_use_summed_attempts(players):
    games = explorer.season_games(players)
    per_game = explorer.stat_lines(games, "player").loc["Avery Finch"]
    assert per_game.GP == 3 and per_game.PTS == pytest.approx(17 / 3)
    assert per_game.MIN == pytest.approx((1830 + 1200 + 60) / 60 / 3)
    # Percentages come from totals, not from averaging each game's percentage.
    assert per_game["FG%"] == pytest.approx(100 * 6 / 14)
    assert per_game["3P%"] == pytest.approx(100 * 3 / 9)
    assert per_game["FT%"] == pytest.approx(50)
    assert per_game["TS%"] == pytest.approx(100 * 17 / (2 * (14 + 0.44 * 4)))
    totals = explorer.stat_lines(games, "player", per_game=False).loc["Avery Finch"]
    assert totals.PTS == 17 and totals.REB == 6 and totals["+/-"] == -3
    assert math.isnan(explorer.stat_lines(games, "player").loc["Blair West · 2", "FT%"])


def test_league_table_splits_and_game_log(players):
    games = explorer.season_games(players)
    table = explorer.league_table(games, players)
    assert table.Player.tolist() == ["Avery Finch", "Blair West · 2", "Blair West · 3"]
    assert table.columns.tolist()[:3] == ["Player", "Team", "GP"]
    assert table.set_index("Player").loc["Blair West · 2", "Team"] == "ICE"
    assert explorer.leaders(table, "PTS", 2).Player.tolist() == ["Avery Finch", "Blair West · 3"]

    finch = games[games.player == "Avery Finch"]
    splits = explorer.splits(finch).set_index("Split")
    assert splits.index.tolist() == ["Season", "Last 10", "Last 5", "Home", "Away"]
    assert splits.loc["Home", "GP"] == 2 and splits.loc["Away", "PTS"] == 7
    log = explorer.game_log(finch)
    assert log.MIN.tolist() == ["1:00", "20:00", "30:30"]
    assert log.Opponent.tolist() == ["vs ICE", "@ ICE", "vs ICE"]
    assert log.FG.tolist() == ["0-0", "2-6", "4-8"] and math.isnan(log["FG%"].iloc[0])
    assert log["Box score"].iloc[-1] == "https://www.nba.com/game/0022600001/box-score"
    assert str(log.Game.dt.tz) == "UTC" and log.Game.iloc[0] == pd.Timestamp("2026-11-03", tz="UTC")
