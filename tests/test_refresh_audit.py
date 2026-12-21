"""Offline refresh checks using invented teams, appearances and game IDs."""

from datetime import date

import pandas as pd
import pytest

from pointsahead.refresh_audit import audit_refresh
from pointsahead.sources import COLUMNS

TODAY = date(2026, 12, 19)


def game(number=16, day="2026-12-19", teams=(0, 1)):
    # Six players per side, 240 minutes each team, final score 102–108.
    return pd.DataFrame([
        (f"{team}-{i}", f"00226{number:05d}", pd.Timestamp(day), "2026-27",
         f"Player {team}-{i}", f"T{team}", 40.0, 17 + side)
        for side, team in enumerate(teams) for i in range(6)
    ], columns=COLUMNS)


@pytest.fixture
def previous():
    return pd.concat([
        game(n + 1, "2026-10-20" if n == 0 else "2026-12-18", (2 * n, 2 * n + 1))
        for n in range(15)
    ], ignore_index=True)


def test_repeat_correction_and_extension(previous):
    report = audit_refresh(previous, previous, today=TODAY)
    assert (report["last"], report["rows"], report["games"]) == ("2026-12-18", 180, 15)
    assert report["minutes"]["discrepancies"] == []
    corrected = previous.copy()
    corrected.loc[0, "pts"] = 0
    assert audit_refresh(corrected, previous, today=TODAY)["scoreless_appearances"] == 1
    extended = pd.concat([corrected, game()], ignore_index=True)
    report = audit_refresh(extended, previous, today=TODAY)
    assert (report["last"], report["rows"], report["games"]) == ("2026-12-19", 192, 16)
    assert (report["games_per_team"], report["max_games_per_team"]) == (1, 2)
    with pytest.raises(ValueError, match="Stale.*2026-12-19"):
        audit_refresh(previous, extended, today=TODAY)


def test_reports_signed_regulation_and_overtime_differences_above_three_seconds(previous):
    new = game()
    new["minutes"] = 265 / 6
    new.loc[0, "minutes"] += 4 / 60
    current = pd.concat([previous, new], ignore_index=True)
    current.loc[0, "minutes"] -= 533 / 60
    current.loc[6, "minutes"] += 3 / 60
    minutes = audit_refresh(current, previous, today=TODAY)["minutes"]
    assert minutes["as_supplied"]["team_games"] == 32
    assert minutes["as_supplied"]["team_games_over_three_seconds"] == 2
    assert minutes["as_supplied"]["max_seconds"] == 533
    assert minutes["discrepancies"] == [
        {"game_id": "0022600001", "date": "2026-10-20", "team": "T0",
         "actual_minutes": pytest.approx(240 - 533 / 60), "expected_minutes": 240,
         "difference_seconds": -533},
        {"game_id": "0022600016", "date": "2026-12-19", "team": "T0",
         "actual_minutes": pytest.approx(265 + 4 / 60), "expected_minutes": 265,
         "difference_seconds": 4},
    ]


@pytest.mark.parametrize("column, replacement", [
    ("game_id", "0022600999"), ("player_id", "replacement"),
    ("game_date", pd.Timestamp("2026-12-17")), ("team", "T1"),
])
def test_new_games_cannot_mask_lost_or_reassigned_history(previous, column, replacement):
    current = pd.concat([previous, game()], ignore_index=True)
    last_row = 11 if column in {"game_id", "game_date"} else 0
    current.loc[:last_row, column] = replacement
    with pytest.raises(ValueError, match="prior player-game"):
        audit_refresh(current, previous, today=TODAY)


@pytest.mark.parametrize("change, error", [
    (lambda g: g.assign(game_id="0042600016"), "game ID"),
    (lambda g: g.assign(season="2025-26"), "2026-27"),
    (lambda g: g.assign(game_date=pd.Timestamp("2026-10-19")), "game date"),
    (lambda g: g.assign(game_date=pd.Timestamp("2026-12-20")), "future"),
    (lambda g: g.iloc[:6], "schedule"),
    (lambda g: g.replace({"team": {"T0": "unknown"}}), "schedule"),
    (lambda g: g.assign(pts=15), "Incomplete"),
    (lambda g: g.assign(minutes=20), "Incomplete"),
    (lambda g: g.iloc[2:], "Incomplete"),
    (lambda g: g.assign(minutes=g.team.map({"T0": 40, "T1": 265 / 6})), "Incomplete"),
])
def test_invalid_new_game(previous, change, error):
    current = pd.concat([previous, change(game())], ignore_index=True)
    with pytest.raises(ValueError, match=error):
        audit_refresh(current, previous, today=TODAY)


def test_teams_cannot_play_twice_in_a_day_even_with_new_players(previous):
    second = game(17, teams=(0, 2))
    second["player_id"] += "-new"
    current = pd.concat([previous, game(), second], ignore_index=True)
    with pytest.raises(ValueError, match="schedule"):
        audit_refresh(current, previous, today=TODAY)


def test_rejects_offseason_even_after_the_date_has_passed(previous):
    current = pd.concat([previous, game(day="2027-05-01")], ignore_index=True)
    with pytest.raises(ValueError, match="game date"):
        audit_refresh(current, previous, today=date(2027, 5, 2))


def test_only_82_games_per_team(previous):
    dates = pd.date_range("2026-12-19", periods=82)
    extra = [game(i, day) for i, day in enumerate(dates, start=16)]
    current = pd.concat([previous, *extra], ignore_index=True)
    with pytest.raises(ValueError, match="schedule"):
        audit_refresh(current, previous, today=dates[-1].date())
