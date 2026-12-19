"""Normalize player appearances and store a complete, replaceable SQLite snapshot."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

from .sources import COLUMNS, load_source

__all__ = ["load_source", "clean_games", "write_games", "read_games"]


def _minutes(values: pd.Series) -> pd.Series:
    """Accept decimal minutes or MM:SS. Explicit non-participation counts as zero."""
    clock = values.str.extract(r"^([0-9]{1,2}):([0-5][0-9])$").astype(float)
    decimal = pd.to_numeric(values, errors="coerce").astype(float)
    combined = decimal.fillna(clock[0] + clock[1] / 60)
    return combined.mask(values.str.upper().isin(["DNP", "DID NOT PLAY"]), 0)


def clean_games(raw_frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Count mutually exclusive exclusions and reject contradictions in surviving rows."""
    missing_columns = sorted(set(COLUMNS) - set(raw_frame))
    if missing_columns:
        raise ValueError("Missing required columns: " + ", ".join(missing_columns))
    games = raw_frame[COLUMNS].copy().reset_index(drop=True)
    for col in COLUMNS:
        games[col] = games[col].astype("string").str.strip().replace("", pd.NA)

    absent = games.isna()
    games["minutes"] = _minutes(games["minutes"])
    games["pts"] = pd.to_numeric(games["pts"], errors="coerce").astype(float)
    games["game_date"] = pd.to_datetime(games["game_date"], format="%Y-%m-%d", errors="coerce")
    season = games["season"].str.extract(r"^([0-9]{4})-([0-9]{2})$").astype(float)
    year = games["game_date"].dt.year
    season_ok = season[1].eq((season[0] + 1) % 100) & (year.eq(season[0]) | year.eq(season[0] + 1))

    # Count a non-appearance even if the source leaves its points cell blank.
    dnp = games["minutes"].eq(0) & (games["pts"].eq(0) | absent["pts"])
    missing = absent.any(axis=1) & ~dnp
    valid = (
        ~missing & season_ok
        & games["minutes"].between(0, 90, inclusive="right")
        & games["pts"].between(0, 150)
        & games["pts"].mod(1).eq(0)
    )
    invalid = ~(dnp | missing | valid)
    games = games.loc[valid].copy()
    games["pts"] = games["pts"].astype("int64")
    duplicates = games.duplicated()
    games = games.loc[~duplicates]
    if games.empty:
        raise ValueError(
            "No valid appearances. Check ISO game dates, YYYY-YY seasons, minutes and points. "
            f"Missing {missing.sum()}, DNP {dnp.sum()}, invalid {invalid.sum()}."
        )

    # A contradiction should be resolved at source, never by an arbitrary 'first' or 'last'.
    if games.duplicated(["player_id", "game_id"]).any():
        raise ValueError("Conflicting player-game records. Resolve duplicate IDs before importing.")
    game_keys = games[["game_id", "game_date", "season"]].drop_duplicates()
    if game_keys["game_id"].duplicated().any():
        raise ValueError("A game_id has inconsistent game dates or seasons across players.")
    if games.duplicated(["player_id", "game_date"]).any():
        raise ValueError("Ambiguous player-date order. Supply one appearance per player per date.")

    games = games.sort_values(["player_id", "game_date"]).reset_index(drop=True)
    audit = {
        "raw_rows": len(raw_frame),
        "missing_rows": int(missing.sum()),
        "dnp_rows": int(dnp.sum()),
        "invalid_rows": int(invalid.sum()),
        "duplicate_rows": int(duplicates.sum()),
        "clean_rows": len(games),
        "players": games["player_id"].nunique(),
        "games": len(game_keys),
        "start": games["game_date"].min().date().isoformat(),
        "end": games["game_date"].max().date().isoformat(),
    }
    return games, audit


def write_games(path: Path, games_frame: pd.DataFrame) -> None:
    """Atomically replace this snapshot. Roll back the deletion on an insert failure."""
    if games_frame.empty:
        raise ValueError("Refusing to replace the games table with an empty snapshot.")
    path.parent.mkdir(parents=True, exist_ok=True)
    games = games_frame[COLUMNS].copy()
    games["game_date"] = games["game_date"].dt.strftime("%Y-%m-%d")
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("BEGIN")
        db.execute("""
            CREATE TABLE IF NOT EXISTS games (
                player_id TEXT NOT NULL,
                game_id TEXT NOT NULL,
                game_date TEXT NOT NULL,
                season TEXT NOT NULL,
                player_name TEXT NOT NULL,
                team TEXT NOT NULL,
                minutes REAL NOT NULL CHECK (minutes > 0 AND minutes <= 90),
                pts INTEGER NOT NULL CHECK (pts BETWEEN 0 AND 150 AND typeof(pts) = 'integer'),
                PRIMARY KEY (player_id, game_id),
                UNIQUE (player_id, game_date)
            )
        """)
        db.execute("CREATE INDEX IF NOT EXISTS player_history ON games (player_id, season, game_date)")
        db.execute("DELETE FROM games")
        db.executemany(
            """INSERT INTO games (player_id, game_id, game_date, season, player_name, team, minutes, pts)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            games.itertuples(index=False, name=None),
        )


def read_games(path: Path) -> pd.DataFrame:
    """Opening read-only prevents a misspelled path from creating a blank database."""
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        games = pd.read_sql_query(
            "SELECT * FROM games ORDER BY player_id, game_date", db, parse_dates=["game_date"]
        )
    for col in ["player_id", "game_id", "season", "player_name", "team"]:
        games[col] = games[col].astype("string")
    return games
