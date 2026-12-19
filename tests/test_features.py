"""Hand-calculated controls that do not depend on a download or a fitted model."""

import numpy as np
import pandas as pd
import pytest

from pointsahead.features import FEATURES, features


def appearances(points=(14, 22, 9, 25, 20, 24, 17), player="01", year=2023):
    return pd.DataFrame({
        "player_id": player, "season": f"{year}-{str(year + 1)[2:]}",
        "game_date": pd.date_range(f"{year}-10-01", periods=len(points)),
        "game_id": [f"{year}-{i}" for i in range(len(points))],
        "team": ["A" if i < 4 else "B" for i in range(len(points))],
        "pts": points, "minutes": np.arange(len(points)) + 20,
    })


def test_baseline_by_hand_and_mutation():
    games = appearances()
    rows = features(games)
    assert rows.loc[:4, FEATURES].isna().all().all()
    assert rows.avg_pts_5.iloc[5:].tolist() == [18, 20]
    assert (rows.pts - rows.avg_pts_5).abs().dropna().tolist() == [6, 3]
    assert (rows.pts - rows.avg_pts_5).abs().mean() == 4.5
    assert rows.loc[5, "std_pts_5"] == pytest.approx(np.std([14, 22, 9, 25, 20]))
    assert rows.loc[5, "avg_minutes_5"] == 22
    assert rows.loc[6, "season_avg_pts"] == 19
    games.loc[5, ["pts", "minutes"]] = [44, 48]
    changed = features(games)
    pd.testing.assert_frame_equal(rows.loc[:5, FEATURES], changed.loc[:5, FEATURES])
    assert changed.loc[6, "avg_pts_5"] == 24


def test_history_is_local_to_player_and_season_but_follows_trades():
    games = pd.concat([appearances(), appearances([90] * 7, "02"),
                       appearances([0] * 6, year=2024)]).sample(frac=1, random_state=5)
    rows = features(games)
    assert rows.avg_pts_5.dropna().tolist() == [18, 20, 0, 90, 90]
    assert rows.loc[5, "team"] == "B"
    assert features(appearances([2, 4, 5])).avg_pts_5.isna().all()


def test_same_calculation_for_replay_and_next_appearance():
    games = appearances()
    before, after = features(games), features(games, through_game=True)
    pd.testing.assert_frame_equal(before[FEATURES], after[FEATURES].shift(1))
    assert after.loc[6, "avg_pts_5"] == 19
    assert pd.isna(after.loc[3, "avg_pts_5"])


def test_ambiguous_days_fail_even_if_ids_differ():
    games = appearances()
    games.loc[1, "game_date"] = games.loc[0, "game_date"]
    with pytest.raises(ValueError, match="ambiguous"):
        features(games)
