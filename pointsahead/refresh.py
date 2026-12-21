"""Manually archive one verified 2026–27 revision without changing the frozen runs."""

from datetime import date, datetime, timezone
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
from platform import python_version
import re
from tempfile import TemporaryDirectory

import pandas as pd

from . import provider
from .artifacts import REPORT, load_run, save_run
from .data import clean_games, load_source, read_games, write_games
from .features import KEY, WINDOW
from .modeling import evaluate
from .nba import audit_nba
from .pipeline import NBA_OUTPUTS
from .refresh_audit import audit_refresh
from .sources import BASE, COLUMNS, DIGESTS, FIT_SEASONS, SEASON_TO_DATE, SNAPSHOT_REVISION

ARCHIVE = Path("runs") / f"refresh-{SEASON_TO_DATE}"
REVISION_ID = re.compile("[0-9a-f]{40}")


def protect_archive(path: Path) -> None:
    """Also protect accepted revisions in a custom archive from other CLI modes."""
    target = path.resolve()
    for folder in (target, *target.parents):
        if REVISION_ID.fullmatch(folder.name) and (folder / REPORT).exists():
            raise ValueError("Choose a path outside the archived refresh.")


def _coverage(rows: pd.DataFrame) -> dict:
    counts = rows.groupby("player_id").size()
    return {
        "games": rows.game_id.nunique(), "appearances": len(rows),
        "players": len(counts), "scored": int((counts - WINDOW).clip(lower=0).sum()),
        "scored_players": int(counts.gt(WINDOW).sum()),
    }


def _changes(current: pd.DataFrame, earlier: pd.DataFrame, revision: str) -> dict:
    """Compare by identity so provider corrections aren't counted as new appearances."""
    old = earlier.set_index(KEY)
    now = current.set_index(KEY).loc[old.index]
    changed = (now[old.columns] != old).any(axis=1)
    before, after = _coverage(earlier), _coverage(current)
    return {
        "revision": revision, "cutoff": earlier.game_date.max().date().isoformat(),
        "before": before, "delta": {key: after[key] - n for key, n in before.items()},
        "corrected_appearances": int(changed.sum()),
    }


def _previous(archive: Path) -> Path | None:
    """Only complete, atomically renamed revision directories are candidates."""
    folders = [p for p in archive.iterdir() if p.is_dir() and REVISION_ID.fullmatch(p.name)]

    def order(path):
        run = json.loads((path / REPORT).read_text(encoding="utf-8"))
        return run["test"]["end"], run["built_at"]

    try:
        return max(folders, key=order, default=None)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Cannot establish the most recent accepted snapshot. Check the archive.") from exc


def _verified_run(path: Path) -> tuple[dict, pd.DataFrame]:
    report, history, _ = load_run(path)
    try:
        source = report["provenance"]["files"][-1]
        if (source["revision"] != path.name or report["test"]["season"] != SEASON_TO_DATE
                or report["refresh"]["cutoff"] != report["test"]["end"]):
            raise ValueError("Saved revision or cutoff disagrees with its archive.")
        if path.name == SNAPSHOT_REVISION and source["sha256"] != DIGESTS[SEASON_TO_DATE]:
            raise ValueError("Archived checksum conflicts with the pinned December 18 snapshot.")
        provider.verify_payload(source, (path / provider.NAME).read_bytes())
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("Incomplete refresh provenance. Check the saved run.") from exc
    return report, history[COLUMNS]


def _prepare(raw: bytes, cache: Path, previous: Path | None, today: date):
    # The original loader verifies each of the two fit inputs and the reference
    # snapshot against its own immutable pin. Reference rows never enter the fit.
    reference, provenance = load_source("nba", cache, test_season=SEASON_TO_DATE)
    checked, _ = clean_games(reference)
    seasons = audit_nba(checked, SEASON_TO_DATE)
    anchor = checked[checked.season == SEASON_TO_DATE]
    prior = _verified_run(previous)[1] if previous else anchor
    try:
        fresh = pd.read_parquet(BytesIO(raw), columns=COLUMNS)
    except (ValueError, OSError, TypeError, KeyError) as exc:
        raise ValueError("Invalid 2026-27 Parquet file or missing required columns.") from exc
    if fresh.empty or fresh.season.isna().any() or not fresh.season.eq(SEASON_TO_DATE).all():
        raise ValueError("Expected only 2026-27 regular-season appearances.")
    fit = reference[reference.season.isin(FIT_SEASONS)]
    games, audit = clean_games(pd.concat([fit, fresh], ignore_index=True))
    if audit["raw_rows"] != audit["clean_rows"]:
        raise ValueError("Refresh contains duplicate, missing, non-playing or invalid rows.")
    current = games[games.season == SEASON_TO_DATE]
    seasons[SEASON_TO_DATE] = audit_refresh(current, prior, today=today)
    audit["seasons"] = seasons
    baseline = _changes(current, anchor, SNAPSHOT_REVISION)
    last = _changes(current, prior, previous.name) if previous else baseline
    status = "unchanged"
    if last["delta"]["games"] > 0:
        status = "expanded"
    elif last["delta"]["appearances"] or last["corrected_appearances"]:
        status = "revised"
    summary = {
        "status": status, "cutoff": seasons[SEASON_TO_DATE]["last"],
        "vs_december_18": baseline, "vs_previous": last,
    }
    return games, audit, provenance, summary


def refresh(archive: Path = ARCHIVE, *, cache: Path = Path("cache"),
            revision: str | None = None) -> tuple[Path, dict, bool]:
    """Return the immutable run directory, report and whether the run already existed."""
    for path in (archive, cache):
        protect_archive(path)
        for reserved in (*NBA_OUTPUTS.values(), Path("runs/demo"), Path("runs/csv")):
            if path.resolve().is_relative_to(reserved.resolve()):
                raise ValueError("Choose an archive and cache outside the existing run directories.")
    if revision is not None and not REVISION_ID.fullmatch(revision):
        raise ValueError("Supply a full lowercase 40-character provider revision.")
    # An explicit replay of an accepted revision can be verified entirely offline.
    if revision and (archive / revision).exists():
        root = archive / revision
        return root, _verified_run(root)[0], True

    pin = provider.resolve_pin(revision)
    if pin["revision"] == SNAPSHOT_REVISION and pin["sha256"] != DIGESTS[SEASON_TO_DATE]:
        raise ValueError("Provider checksum conflicts with the pinned December 18 snapshot.")
    archive.mkdir(parents=True, exist_ok=True)
    previous = _previous(archive)
    root = archive / pin["revision"]
    if root.exists():
        if root != previous:
            raise ValueError("Stale provider revision. A later refresh is already available.")
        saved, _ = _verified_run(root)
        saved_pin = saved["provenance"]["files"][-1]
        if any(saved_pin.get(key) != value for key, value in pin.items()):
            raise ValueError("Provider metadata disagrees with the previously accepted revision.")
        return root, saved, True

    payload = provider.download(pin)
    retrieved = datetime.now(timezone.utc).isoformat()
    games, audit, provenance, summary = _prepare(payload, cache, previous, date.today())
    provenance["source"] = f"{BASE}/blob/{pin['revision']}/README.md"
    provenance["files"][-1] = {
        **pin, "retrieved_at": retrieved, "rows": audit["seasons"][SEASON_TO_DATE]["rows"],
    }
    with TemporaryDirectory(dir=archive) as tmp:
        staged = Path(tmp) / pin["revision"]
        staged.mkdir()
        (staged / provider.NAME).write_bytes(payload)
        database = staged / "games.sqlite"
        write_games(database, games)
        results, history, predictions = evaluate(read_games(database))
        report = {
            "mode": "nba", "built_at": datetime.now(timezone.utc).isoformat(),
            "provenance": provenance, "audit": audit, "refresh": summary,
            "versions": {"python": python_version(), **{
                pkg: version(pkg) for pkg in ("pandas", "numpy", "scikit-learn", "pyarrow")
            }},
            **results,
        }
        save_run(staged, report, history, predictions)
        _verified_run(staged)  # Check the saved raw file too, before making the run visible.
        # A failed build leaves no visible revision. Never replace an accepted run.
        if _previous(archive) != previous:
            raise ValueError("Another refresh finished during this build. Retry against that snapshot.")
        staged.rename(root)
    return root, report, False
