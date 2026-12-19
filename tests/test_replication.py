"""Protect the frozen fit and the delayed holdout with invented, offline games."""

import numpy as np
import pandas as pd
import pytest

from pointsahead import modeling
from pointsahead.data import clean_games, load_source
from pointsahead.features import FEATURES, KEY


@pytest.fixture(scope="module")
def replication(tmp_path_factory):
    raw, _ = load_source("demo", tmp_path_factory.mktemp("replication"))
    games, _ = clean_games(raw)
    later = games.season == "2023-24"
    games.loc[later, "game_date"] += pd.DateOffset(years=2)
    games.loc[later, "game_id"] = games.loc[later, "game_id"].str.replace("2023-24", "2025-26")
    games.loc[later, "season"] = "2025-26"
    # One late arrival has just five appearances. Another misses every other game.
    number = games.groupby(["season", "player_id"]).cumcount()
    omit = ((games.player_id == "demo-01") & (number % 2 == 0)) | (
        (games.player_id == "demo-02") & (number < 31)
    )
    return games[~(later & omit)].sample(frac=1, random_state=5)


def expected_rows(games, season):
    """Derive eligibility directly from appearance order, independently of features()."""
    rows = games[games.season == season].sort_values("game_date")
    enough_history = rows.groupby("player_id").cumcount() >= 5
    return rows[enough_history].sort_values(KEY).reset_index(drop=True)


def test_original_training_and_refit_keys_only(replication, monkeypatch):
    calls = []
    fit = modeling.fit

    def record_fit(rows):
        calls.append(rows.copy())
        return fit(rows)

    monkeypatch.setattr(modeling, "fit", record_fit)
    report, _, _ = modeling.evaluate(replication)
    train = expected_rows(replication, "2021-22")
    validation = expected_rows(replication, "2022-23")
    assert len(calls) == 2
    for fitted, expected in zip(calls, [train, pd.concat([train, validation])], strict=True):
        columns = ["season", *KEY, "pts"]
        pd.testing.assert_frame_equal(
            fitted.sort_values(KEY)[columns].reset_index(drop=True),
            expected.sort_values(KEY)[columns].reset_index(drop=True),
        )
    assert report["training_cutoff"] == validation.game_date.max().date().isoformat()
    assert report["test"]["season"] == "2025-26"


def test_later_scores_enter_history_only_after_the_appearance(replication):
    _, _, original = modeling.evaluate(replication)
    player = "demo-00"
    dates = sorted(original.loc[original.player_id == player, "game_date"])
    current, following = dates[5:7]
    changed = replication.copy()
    target = (changed.player_id == player) & (changed.game_date == current)
    changed.loc[target, "pts"] += 20
    changed.loc[target, "minutes"] += 5
    changed.loc[changed.game_date > current, ["pts", "minutes"]] = [70, 45]
    _, _, updated = modeling.evaluate(changed)

    # Check every player through the mutation date. A team or global leak fails too.
    before = original.game_date <= current
    columns = KEY + FEATURES + modeling.METHODS
    pd.testing.assert_frame_equal(original.loc[before, columns], updated.loc[before, columns])
    next_row = (original.player_id == player) & (original.game_date == following)
    inputs = ["last_pts", "baseline", "avg_minutes_5"]
    delta = updated.loc[next_row, inputs] - original.loc[next_row, inputs]
    assert delta.iloc[0].tolist() == pytest.approx([20, 4, 1])


def test_all_methods_score_the_same_later_appearances(replication):
    report, _, rows = modeling.evaluate(replication)
    expected = expected_rows(replication, "2025-26")
    columns = [*KEY, "game_date", "pts"]
    pd.testing.assert_frame_equal(rows.sort_values(KEY)[columns].reset_index(drop=True),
                                  expected[columns])
    assert rows[modeling.METHODS].notna().all().all()
    assert report["test"]["n"] == len(expected)
    baseline = (rows.pts - rows.baseline).abs().mean()
    for method in modeling.METHODS:
        errors = (rows.pts - rows[method]).abs()
        np.testing.assert_allclose(rows[method + "_error"], errors)
        assert report["test"]["mae"][method] == pytest.approx(errors.mean())
        assert report["test"]["delta"][method] == pytest.approx(errors.mean() - baseline)

    # Equal lengths can hide a substituted key or the same duplicated target on both sides.
    forecasts = rows[KEY + modeling.METHODS].copy()
    forecasts.loc[forecasts.index[0], "game_id"] = "unseen"
    with pytest.raises(ValueError, match="key"):
        modeling.score(rows, forecasts)
    duplicate = pd.concat([rows.iloc[:1], rows])
    with pytest.raises(ValueError, match="key"):
        modeling.score(duplicate, duplicate[KEY + modeling.METHODS])
