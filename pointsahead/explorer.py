"""Shape the published season into player and league tables. No model runs here."""

from collections import Counter

import pandas as pd

from .public_season import STATS

METHOD_KEYS = ("baseline", "linear", "forest")
LABELS = {
    "minutes": "MIN", "pts": "PTS", "reb": "REB", "ast": "AST", "stl": "STL", "blk": "BLK",
    "tov": "TOV", "pf": "PF", "fgm": "FGM", "fga": "FGA", "fg3m": "3PM", "fg3a": "3PA",
    "ftm": "FTM", "fta": "FTA", "oreb": "OREB", "dreb": "DREB", "plus_minus": "+/-",
}
SHOOTING = {"FG%": ("fgm", "fga"), "3P%": ("fg3m", "fg3a"), "FT%": ("ftm", "fta")}
# Display order shared by the league table and the player splits.
COLUMNS = ["GP", "MIN", "PTS", "REB", "AST", "STL", "BLK", "TOV", "PF", "FGM", "FGA", "FG%",
           "3PM", "3PA", "3P%", "FTM", "FTA", "FT%", "TS%", "OREB", "DREB", "+/-"]


def roster(players: list[dict]) -> dict[str, dict]:
    """Label each player by name, adding the ID only when two players share a name."""
    counts = Counter(p["name"] for p in players)
    return {p["name"] if counts[p["name"]] == 1 else f"{p['name']} · {p['id']}": p for p in players}


def season_games(players: list[dict]) -> pd.DataFrame:
    """One row per appearance, with the label used by the player picker."""
    frames = []
    for label, player in roster(players).items():
        frame = pd.DataFrame(player["games"])
        frame.insert(0, "player", label)
        frame.insert(1, "player_id", player["id"])
        frames.append(frame)
    games = pd.concat(frames, ignore_index=True)
    games["game_date"] = pd.to_datetime(games.game_date, format="%Y-%m-%d")
    games["minutes"] = games.seconds / 60
    for method in METHOD_KEYS:
        games[method] = games[method].astype(float)
    return games


def stat_lines(games: pd.DataFrame, by, *, per_game: bool = True) -> pd.DataFrame:
    """Averages divide season totals by games played. Percentages use summed attempts."""
    grouped = games.groupby(by, sort=False)
    sums = grouped[["minutes", *STATS]].sum()
    played = grouped.size()
    values = sums.div(played, axis=0) if per_game else sums
    table = values.rename(columns=LABELS)
    table.insert(0, "GP", played)
    for label, (made, attempts) in SHOOTING.items():
        table[label] = 100 * sums[made] / sums[attempts].where(sums[attempts] > 0)
    shots = 2 * (sums.fga + 0.44 * sums.fta)
    table["TS%"] = 100 * sums.pts / shots.where(shots > 0)
    return table[COLUMNS]


def league_table(games: pd.DataFrame, players: list[dict], *, per_game: bool = True) -> pd.DataFrame:
    """Every player in the season, with their latest team and saved linear forecasts."""
    lines = stat_lines(games, "player", per_game=per_game)
    meta = pd.DataFrame([{
        "player": label, "Team": p["team"],
        "Next forecast": p["next"]["linear"] if p["next"] else None,
        "Forecast MAE": p["mae"]["linear"] if p["mae"] else None,
    } for label, p in roster(players).items()]).set_index("player")
    table = meta.join(lines, how="inner")
    table.index.name = "Player"
    return table.reset_index()[["Player", "Team", *COLUMNS, "Next forecast", "Forecast MAE"]]


def splits(games: pd.DataFrame) -> pd.DataFrame:
    """Season, recent form and venue averages for one player's appearances."""
    ordered = games.sort_values("game_date")
    parts = {"Season": ordered, "Last 10": ordered.tail(10), "Last 5": ordered.tail(5),
             "Home": ordered[ordered.home], "Away": ordered[~ordered.home]}
    rows = pd.concat([part.assign(split=name) for name, part in parts.items() if len(part)])
    table = stat_lines(rows, "split")
    table.index.name = "Split"
    return table.reset_index()


def leaders(table: pd.DataFrame, column: str, n: int = 5) -> pd.DataFrame:
    """Ties keep alphabetical order so the list never shuffles between reruns."""
    return table.sort_values([column, "Player"], ascending=[False, True]).head(n)


def clock(seconds: int) -> str:
    return f"{seconds // 60}:{seconds % 60:02d}"


def game_log(games: pd.DataFrame) -> pd.DataFrame:
    """Most recent first, with shooting as made-attempted and a link to the official box score."""
    log = games.sort_values("game_date", ascending=False)
    shooting = {}
    for label, (made, attempts) in SHOOTING.items():
        shooting[label[:-1]] = log[made].astype(str) + "-" + log[attempts].astype(str)
        shooting[label] = 100 * log[made] / log[attempts].where(log[attempts] > 0)
    return pd.DataFrame({
        "Game": pd.to_datetime(log.game_date.dt.strftime("%Y-%m-%d"), utc=True),
        "Team": log.team,
        "Opponent": log.home.map({True: "vs ", False: "@ "}) + log.opponent,
        "MIN": log.seconds.map(clock),
        "PTS": log.pts, "REB": log.reb, "AST": log.ast, "STL": log.stl, "BLK": log.blk,
        "TOV": log.tov, "PF": log.pf, **shooting,
        "OREB": log.oreb, "DREB": log.dreb, "+/-": log.plus_minus,
        "Five-game average": log.baseline, "Linear regression": log.linear,
        "Random forest": log.forest,
        "Box score": "https://www.nba.com/game/" + log.game_id + "/box-score",
    })
