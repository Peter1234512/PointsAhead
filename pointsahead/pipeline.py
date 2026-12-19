"""Reproducible source → SQLite → forecasts → dashboard snapshot."""

from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from platform import python_version
from tempfile import TemporaryDirectory

from .artifacts import FILES, REPORT, load_run, save_run
from .data import clean_games, load_source, read_games, write_games
from .modeling import evaluate
from .nba import audit_nba
from .sources import HOLDOUTS, ORIGINAL, REPLICATION

NBA_OUTPUTS = {
    season: Path("runs") / ("nba" if season == ORIGINAL else f"nba-{season}")
    for season in HOLDOUTS
}


def build(mode: str, root: Path, *, cache: Path = Path("cache"), csv_path: Path | None = None,
          test_season: str | None = None) -> dict:
    """Prepare an isolated snapshot so failed input or fitting leaves the last run usable."""
    if mode == "nba":
        reserved = {path.resolve() for season, path in NBA_OUTPUTS.items()
                    if season != (test_season or ORIGINAL)}
        if root.resolve() in reserved:
            raise ValueError("Use a separate output directory for each NBA test season.")
    raw, provenance = load_source(mode, cache, csv_path, test_season=test_season)
    games, audit = clean_games(raw)
    if mode == "nba":
        audit["seasons"] = audit_nba(games, test_season or ORIGINAL)
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as directory:
        staged = Path(directory)
        database = staged / "games.sqlite"
        write_games(database, games)
        results, history, predictions = evaluate(
            read_games(database), check_clock=test_season == REPLICATION
        )
        report = {
            "mode": mode, "built_at": datetime.now(timezone.utc).isoformat(),
            "provenance": provenance, "audit": audit,
            "versions": {"python": python_version(), **{
                package: version(package) for package in ("pandas", "numpy", "scikit-learn", "pyarrow")
            }},
            **results,
        }
        save_run(staged, report, history, predictions)
        load_run(staged)  # fail before replacing anything if the files disagree
        for name in (*FILES, REPORT):  # publish the report last
            (staged / name).replace(root / name)
    return report
