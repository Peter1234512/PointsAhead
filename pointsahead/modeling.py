"""Chronological evaluation. The models see only the five columns in FEATURES."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

from .features import FEATURES, KEY, features
from .nba import clock_minutes

METHODS = ["baseline", "linear", "forest"]
ROLES = ["train", "validation", "test"]
FOREST = dict(n_estimators=64, max_depth=10, min_samples_leaf=20, random_state=42, n_jobs=1)


def split_seasons(games: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Check boundaries on *all* games before dropping warmups."""
    seasons = sorted(games.season.unique())
    if len(seasons) != 3:
        raise ValueError("Supply exactly three seasons for training, validation and testing.")
    if games.groupby("game_id").season.nunique().max() != 1:
        raise ValueError("A game cannot belong to multiple seasons.")
    parts = {}
    previous_end = None
    for role, season in zip(ROLES, seasons, strict=True):
        part = games[games.season == season].copy()
        if previous_end is not None and part.game_date.min() <= previous_end:
            raise ValueError("Seasons overlap. Each split must start after the previous one ends.")
        previous_end = part.game_date.max()
        parts[role] = part
    return parts


def eligible(games: pd.DataFrame) -> pd.DataFrame:
    matrix = features(games)
    rows = matrix[matrix.avg_pts_5.notna()].copy()
    if rows.empty:
        raise ValueError(f"Season {games.season.iloc[0]} needs at least six games by one player.")
    if not np.isfinite(rows[FEATURES]).all().all():
        raise ValueError("A required feature is missing or infinite on an eligible row.")
    return rows


def fit(train: pd.DataFrame) -> dict:
    """Predeclared settings. No learned imputation, scaling or feature selection."""
    models = {"linear": LinearRegression(), "forest": RandomForestRegressor(**FOREST)}
    for estimator in models.values():
        estimator.fit(train[FEATURES], train.pts)
    return models


def forecast(models: dict, rows: pd.DataFrame) -> pd.DataFrame:
    """Retain keys through prediction so an ordering mistake is detectable."""
    result = rows[KEY].copy()
    result["baseline"] = rows.avg_pts_5
    for name in ("linear", "forest"):
        result[name] = models[name].predict(rows[FEATURES])
    return result


def score(rows: pd.DataFrame, forecasts: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    if rows.empty or rows.duplicated(KEY).any() or not rows[KEY].reset_index(drop=True).equals(
        forecasts[KEY].reset_index(drop=True)
    ):
        raise ValueError("Every forecast must match one eligible player-game key in order.")
    if not set(METHODS).issubset(forecasts) or not np.isfinite(forecasts[METHODS]).all().all():
        raise ValueError("Missing or non-finite forecast. Check every method before scoring.")
    result = rows.copy()
    mae = {}
    for name in METHODS:
        result[name] = forecasts[name].to_numpy()
        result[f"{name}_error"] = (result.pts - result[name]).abs()
        mae[name] = float(mean_absolute_error(result.pts, result[name]))
    return result, {
        "mae": mae,
        "delta": {name: value - mae["baseline"] for name, value in mae.items()},
        "best": [name for name in METHODS if mae[name] == min(mae.values())],
    }


def next_appearances(models: dict, games: pd.DataFrame) -> pd.DataFrame:
    """Save postgame forecasts, including a first forecast after game five.

    Any as-of query can now select the latest completed appearance at or before
    the cutoff. It never needs the date, opponent or outcome of a future game.
    """
    history = features(games, through_game=True)
    ready = history[history.avg_pts_5.notna()]
    predictions = forecast(models, ready)
    for name in METHODS:
        history["next_" + name] = predictions[name]  # align by row, retain warmup NaNs
    return history.drop(columns=FEATURES)


def coverage(games: pd.DataFrame, rows: pd.DataFrame) -> dict:
    return {
        "season": str(games.season.iloc[0]),
        "start": games.game_date.min().date().isoformat(),
        "end": games.game_date.max().date().isoformat(),
        "first_scored_date": rows.game_date.min().date().isoformat(),
        "last_scored_date": rows.game_date.max().date().isoformat(),
        "games": games.game_id.nunique(), "appearances": len(games),
        "scored_games": rows.game_id.nunique(),
        "all_players": games.player_id.nunique(), "players": rows.player_id.nunique(),
        "n": len(rows), "warmups": len(games) - len(rows),
    }


def evaluate(games: pd.DataFrame, *, check_clock: bool = False) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    parts = split_seasons(games)
    train = eligible(parts["train"])
    validation = eligible(parts["validation"])
    initial = fit(train)
    _, validation_scores = score(validation, forecast(initial, validation))

    # Settings are fixed in advance. Refit once, then keep these estimators fixed.
    final = fit(pd.concat([train, validation], ignore_index=True))
    test = eligible(parts["test"])
    predictions, test_scores = score(test, forecast(final, test))
    history = next_appearances(final, parts["test"])
    if check_clock:
        # Keep the original numeric inputs for the main run. The alternative
        # reuses the fitted objects and is scored against the same ordered keys.
        adjusted = parts["test"].assign(minutes=clock_minutes(parts["test"].minutes))
        _, test_scores["clock_minutes_check"] = score(test, forecast(final, eligible(adjusted)))
    report = {
        "features": FEATURES,
        "settings": {"linear": final["linear"].get_params(), "forest": FOREST},
        "training_cutoff": parts["validation"].game_date.max().date().isoformat(),
        "protocol": "Fixed settings. Validate on season two, refit once on seasons one and two.",
        "train": coverage(parts["train"], train),
        "validation": {**coverage(parts["validation"], validation), **validation_scores},
        "test": {**coverage(parts["test"], test), **test_scores},
        "eligible_rows": len(train) + len(validation) + len(test),
    }
    return report, history, predictions
