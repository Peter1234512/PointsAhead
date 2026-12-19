import numpy as np
import pandas as pd
import pytest

from pointsahead.data import clean_games, load_source
from pointsahead.features import FEATURES, KEY
from pointsahead.modeling import (
    METHODS, eligible, evaluate, fit, forecast, next_appearances, score, split_seasons,
)


@pytest.fixture(scope="module")
def games(tmp_path_factory):
    raw, _ = load_source("demo", tmp_path_factory.mktemp("demo"))
    return clean_games(raw)[0]


def test_global_split_precedes_warmup_removal(games):
    parts = split_seasons(games)
    train, valid, test = parts.values()
    assert train.game_date.max() < valid.game_date.min()
    assert valid.game_date.max() < test.game_date.min()
    with pytest.raises(ValueError, match="three seasons"):
        split_seasons(train)
    bad = games.copy()
    bad.loc[valid.index[0], "game_date"] = train.game_date.max()
    with pytest.raises(ValueError, match="overlap"):
        split_seasons(bad)
    bad = games.copy()
    bad.loc[test.index[0], "game_id"] = valid.game_id.iloc[0]
    with pytest.raises(ValueError, match="multiple seasons"):
        split_seasons(bad)
    with pytest.raises(ValueError, match="six games"):
        eligible(test.head(5))


def test_alignment_and_mae(games):
    rows = eligible(split_seasons(games)["test"]).iloc[:2].copy()
    rows["pts"] = [24, 17]
    yhat = rows[KEY].assign(baseline=[18, 20], linear=[23.25, 17], forest=[15, 20])
    output, scores = score(rows, yhat)
    assert scores["mae"] == {"baseline": 4.5, "linear": .375, "forest": 6}
    assert scores["delta"] == {"baseline": 0, "linear": -4.125, "forest": 1.5}
    assert output.baseline_error.tolist() == [6, 3]
    for invalid in (yhat.iloc[::-1], yhat.head(1), yhat.drop(columns="linear"),
                    yhat.assign(forest=np.nan), yhat.assign(baseline=np.inf)):
        with pytest.raises(ValueError):
            score(rows, invalid)


def test_as_of_forecast_matches_next_replay_and_uses_no_future_outcomes(games):
    parts = split_seasons(games)
    models = fit(eligible(parts["train"]))
    test = parts["test"]
    cutoff = sorted(test.game_date.unique())[10]
    prefix = test[test.game_date <= cutoff]
    prior_rows = eligible(prefix)
    prior_forecasts = forecast(models, prior_rows)
    updated = test.copy()
    updated.loc[updated.game_date >= cutoff, ["pts", "minutes"]] = [76, 45]
    modified = eligible(updated)
    same_span = modified[modified.game_date <= cutoff]
    pd.testing.assert_frame_equal(prior_rows[KEY + FEATURES].reset_index(drop=True),
                                  same_span[KEY + FEATURES].reset_index(drop=True))
    pd.testing.assert_frame_equal(prior_forecasts.reset_index(drop=True),
                                  forecast(models, same_span).reset_index(drop=True))
    history = next_appearances(models, test)
    for method in METHODS:
        replay = forecast(models, eligible(test))
        prior = history.groupby("player_id")["next_" + method].shift(1).dropna()
        np.testing.assert_allclose(prior, replay[method], atol=1e-10)
        assert prior.index.equals(replay.index)


def test_test_outcomes_never_refit_models(games):
    # Replace *all* test labels except the first five appearances. First test
    # forecasts must stay identical even though later targets radically change.
    changed = games.copy()
    test = split_seasons(games)["test"]
    changed.loc[test.groupby("player_id").cumcount().loc[lambda x: x >= 5].index, "pts"] = 99
    runs = [evaluate(source) for source in [games, changed]]
    assert runs[0][0]["validation"] == runs[1][0]["validation"]
    first = [run[2].groupby("player_id").first()[METHODS] for run in runs]
    pd.testing.assert_frame_equal(*first)
