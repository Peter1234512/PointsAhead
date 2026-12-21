"""Coverage checks for successive, cleaned 2026–27 regular-season snapshots."""

from datetime import date

import pandas as pd

from .nba import EXPECTED, minutes_audit
from .sources import SEASON_TO_DATE


def comparisons(summary: dict):
    """Show one comparison when the December 18 pin is also the prior snapshot."""
    anchor, prior = summary["vs_december_18"], summary["vs_previous"]
    if anchor == prior:
        yield "December 18 (prior snapshot)", anchor
    else:
        yield "December 18", anchor
        yield "Prior snapshot", prior


def _check_continuity(current: pd.DataFrame, previous: pd.DataFrame, today: date) -> None:
    if current.empty or not current.season.eq(SEASON_TO_DATE).all():
        raise ValueError(f"Expected only {SEASON_TO_DATE} regular-season appearances.")
    if not current.game_id.str.fullmatch(r"00226[0-9]{5}").all():
        raise ValueError("Invalid 2026–27 regular-season game ID.")
    # Use the pinned opener and a broad April season boundary. The provider's
    # observed dates, not an assumed final fixture, determine the actual cutoff.
    opener = pd.Timestamp(EXPECTED[SEASON_TO_DATE][1])
    latest = pd.Timestamp(min(today, date(2027, 4, 30)))
    if not current.game_date.between(opener, latest).all():
        raise ValueError(f"Invalid or future game date. Expected {opener.date()} through {latest.date()}.")
    cutoff = previous.game_date.max().date()
    if current.game_date.max().date() < cutoff:
        raise ValueError(f"Stale snapshot. The previous cutoff was {cutoff}.")

    # Equal counts can hide a missing game or a player replaced by someone else.
    # Keep the schedule and keys, but allow corrected box scores and backfills.
    keys = ["game_id", "player_id", "game_date", "team"]
    prior = pd.MultiIndex.from_frame(previous[keys])
    missing = prior.difference(pd.MultiIndex.from_frame(current[keys]))
    if len(missing):
        raise ValueError(f"Stale snapshot. Missing or reassigned {len(missing)} prior player-game "
                         f"records, including game {missing[0][0]}.")


def _check_completed_games(sides: pd.DataFrame) -> list[dict]:
    # Match minutes_audit's nearest regulation/OT total and rounding at the 3s threshold.
    overtime = ((sides.minutes - 240) / 25).round().clip(lower=0)
    sides["expected"] = (240 + 25 * overtime).astype(int)
    sides["seconds"] = ((sides.minutes - sides.expected) * 60).round(6)
    games = sides.groupby("game_id")
    # A shortfall of half an overtime or more cannot reliably identify a finished
    # period. Smaller discrepancies remain visible without changing the data.
    if (sides.players.lt(5).any() or sides.seconds.abs().ge(12.5 * 60).any()
            or sides.longest.gt(48 + 5 * overtime + 3 / 60).any()
            or not games.expected.nunique().eq(1).all()
            or not games.points.nunique().eq(2).all()):
        raise ValueError("Incomplete or implausible game. Check rosters, scores and team minutes.")
    flagged = sides.loc[sides.seconds.abs() > 3].sort_values(["game_date", "game_id", "team"])
    return [
        {"game_id": row.game_id, "date": row.game_date.date().isoformat(), "team": row.team,
         "actual_minutes": row.minutes, "expected_minutes": row.expected,
         "difference_seconds": row.seconds}
        for row in flagged.itertuples()
    ]


def audit_refresh(current: pd.DataFrame, previous: pd.DataFrame, *, today: date) -> dict:
    """Audit a candidate against a trusted snapshot. Both must come from clean_games."""
    _check_continuity(current, previous, today)
    sides = current.groupby(["game_id", "game_date", "team"], as_index=False).agg(
        minutes=("minutes", "sum"), longest=("minutes", "max"),
        players=("player_id", "size"), points=("pts", "sum"),
    )
    per_team = sides.groupby("team").size()
    per_game = sides.groupby("game_id").size()
    if (len(per_team) != 30 or set(per_team.index) != set(previous.team)
            or not per_team.between(1, 82).all()
            or not per_game.eq(2).all() or sides.duplicated(["team", "game_date"]).any()):
        raise ValueError("Invalid NBA schedule. Check team counts, matchups and double bookings.")
    discrepancies = _check_completed_games(sides)
    minutes = minutes_audit(current, check_clock=False)
    minutes["discrepancies"] = discrepancies
    return {
        "rows": len(current), "first": current.game_date.min().date().isoformat(),
        "last": current.game_date.max().date().isoformat(), "games": len(per_game),
        "teams": len(per_team), "games_per_team": int(per_team.min()),
        "max_games_per_team": int(per_team.max()), "teams_per_game": int(per_game.min()),
        "game_dates": current.game_date.nunique(), "scoreless_appearances": int(current.pts.eq(0).sum()),
        "minutes": minutes,
    }
