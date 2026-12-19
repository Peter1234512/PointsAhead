"""Coverage checks for the pinned NBA logs, kept separate from CSV and demo rules."""

import numpy as np
import pandas as pd

from .sources import FIT_SEASONS, REPLICATION, SEASON_TO_DATE

# Provider's row count, date bounds and game count at each pinned revision.
EXPECTED = {
    "2021-22": (25_826, "2021-10-19", "2022-04-10", 1_230),
    "2022-23": (25_687, "2022-10-18", "2023-04-09", 1_230),
    "2023-24": (26_095, "2023-10-24", "2024-04-14", 1_230),
    "2025-26": (26_648, "2025-10-21", "2026-04-12", 1_230),
    "2026-27": (8_975, "2026-10-20", "2026-12-18", 407),
}


def clock_minutes(minutes: pd.Series) -> pd.Series:
    """Alternative interpretation specific to the 2025-26 source. 12.60 becomes 13."""
    ticks = (minutes * 100).round().astype(int)
    seconds = ticks % 100
    if (seconds > 60).any() or not np.allclose(ticks, minutes * 100, rtol=0, atol=1e-7):
        raise ValueError("Unexpected precision or seconds in the 2025-26 minutes field.")
    return ticks // 100 + seconds / 60


def minutes_audit(games: pd.DataFrame, *, check_clock: bool = True) -> dict:
    """Check team totals for diagnostics only. No team totals enter a forecast."""
    def discrepancy(values):
        totals = values.groupby([games.game_id, games.team]).sum()
        # Five players × 48 regulation minutes, plus five × 5 minutes per overtime.
        overtime = ((totals - 240) / 25).round().clip(lower=0)
        errors = (totals - (240 + 25 * overtime)).abs()
        seconds = (errors * 60).round(6)
        return {"mean_absolute_minutes": float(errors.mean()), "max_seconds": float(seconds.max()),
                "team_games": len(totals), "team_games_over_three_seconds": int(seconds.gt(3).sum())}

    minutes = games.minutes
    result = {
        "fractional_rows": int(minutes.mod(1).ne(0).sum()),
        "as_supplied": discrepancy(minutes),
    }
    if check_clock:
        result["seconds_equal_60"] = int((minutes * 100).round().mod(100).eq(60).sum())
        result["as_clock"] = discrepancy(clock_minutes(minutes))
    return result


def audit_nba(games: pd.DataFrame, test_season: str) -> dict:
    """Reject coverage inconsistent with the pinned seasons before fitting."""
    expected = (*FIT_SEASONS, test_season)
    if tuple(sorted(games.season.unique())) != expected:
        raise ValueError(f"Expected only NBA seasons {expected}.")
    result = {}
    for season in expected:
        rows = games.loc[games.season == season]
        first, last = (day.date().isoformat() for day in (rows.game_date.min(), rows.game_date.max()))
        team_games = rows[["team", "game_id", "game_date"]].drop_duplicates()
        per_team = team_games.groupby("team").size()
        per_game = team_games.groupby("game_id").size()
        regular_id = rows.game_id.str.fullmatch(r"002" + season[2:4] + r"[0-9]{5}")
        min_team_games = 1 if season == SEASON_TO_DATE else 82
        if ((len(rows), first, last, len(per_game)) != EXPECTED[season] or not regular_id.all()
                or len(per_team) != 30 or not per_team.between(min_team_games, 82).all()
                or not per_game.eq(2).all()
                or team_games.duplicated(["team", "game_date"]).any()):
            raise ValueError(f"Unexpected NBA coverage in {season}. Check rows, dates and team schedules.")
        result[season] = {
            "rows": len(rows), "first": first, "last": last, "games": len(per_game),
            "teams": len(per_team), "games_per_team": int(per_team.min()),
            "teams_per_game": int(per_game.min()), "game_dates": rows.game_date.nunique(),
            "scoreless_appearances": int(rows.pts.eq(0).sum()),
        }
        if season == SEASON_TO_DATE:
            result[season]["max_games_per_team"] = int(per_team.max())
        if season in (REPLICATION, SEASON_TO_DATE):
            result[season]["minutes"] = minutes_audit(rows, check_clock=season == REPLICATION)
    return result
