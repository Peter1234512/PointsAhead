"""Point-in-time features for one player within one regular season."""

import pandas as pd

GROUP = ["player_id", "season"]
KEY = ["player_id", "game_id"]
FEATURES = ["last_pts", "avg_pts_5", "avg_minutes_5", "std_pts_5", "season_avg_pts"]
WINDOW = 5


def features(games: pd.DataFrame, *, through_game: bool = False) -> pd.DataFrame:
    """Attach five features before each game, or just after it for the next forecast.

    Every row stays in the result, including warmups. The same calculation handles
    both clocks. Only the amount of history visible on each row changes.
    """
    if games.duplicated(KEY).any() or games.duplicated(["player_id", "game_date"]).any():
        raise ValueError("Resolve repeated games or ambiguous player dates before rolling.")
    rows = games.sort_values([*GROUP, "game_date"]).reset_index(drop=True)
    groups = [rows[column] for column in GROUP]
    history = rows[["pts", "minutes"]].astype(float)
    if not through_game:
        history = history.groupby(groups, sort=False).shift(1)

    by_player = history.groupby(groups, sort=False)
    window = by_player.rolling(WINDOW, min_periods=WINDOW)
    # Drop grouping levels to align on the original, unique row index.
    means = window.mean().droplevel([0, 1])
    rows["last_pts"] = history.pts
    rows["avg_pts_5"] = means.pts
    rows["avg_minutes_5"] = means.minutes
    rows["std_pts_5"] = window["pts"].std(ddof=0).droplevel([0, 1])
    count = by_player.cumcount() + int(through_game)
    rows["season_avg_pts"] = by_player.pts.cumsum() / count.where(count > 0)
    rows.loc[count < WINDOW, FEATURES] = float("nan")
    return rows
