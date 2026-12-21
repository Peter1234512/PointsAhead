"""Select a configured saved run or read the packaged synthetic demo."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from .artifacts import REPORT, code_id, load_run, save_run

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = PROJECT_ROOT / "runs" / "nba"
DEMO_BUNDLE = Path(__file__).with_name("demo_snapshot.zip")
HOSTED_DEMO_BUNDLE = Path(__file__).with_name("season_demo_snapshot.zip")
TABLES = ("history.parquet", "predictions.parquet")


def selected_run() -> Path | None:
    configured = os.environ.get("POINTSAHEAD_RUN")
    if configured:
        return Path(configured).expanduser()
    if DEFAULT_RUN.exists():
        return DEFAULT_RUN
    return None


def load_bundled_demo(path: Path = DEMO_BUNDLE) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    try:
        with ZipFile(path) as bundle:
            report = json.loads(bundle.read(REPORT))
            if report["mode"] != "demo" or report["provenance"]["mode"] != "demo":
                raise ValueError("The bundled run must be synthetic.")
            if report["code_id"] != code_id():
                raise ValueError("Rebuild the bundled demo for the current pipeline.")
            tables = []
            for name in TABLES:
                content = bundle.read(name)
                if sha256(content).hexdigest() != report["digests"][name]:
                    raise ValueError(f"The bundled demo's {name} does not match its report.")
                tables.append(pd.read_parquet(BytesIO(content)))
    except (KeyError, TypeError) as exc:
        raise ValueError("The bundled demo snapshot is incomplete.") from exc
    return report, tables[0], tables[1]


def _build_hosted_demo(root: Path) -> None:
    from .data import clean_games, load_source, write_games
    from .modeling import evaluate
    from .sources import ORIGINAL, SEASON_TO_DATE

    raw, provenance = load_source("demo", root)
    holdout = raw.season.eq(ORIGINAL)
    dates = pd.to_datetime(raw.loc[holdout, "game_date"])
    dates = dates + (pd.Timestamp("2026-10-20") - dates.min())
    raw.loc[holdout, "game_date"] = dates.dt.strftime("%Y-%m-%d")
    raw.loc[holdout, "game_id"] = raw.loc[holdout, "game_id"].str.replace(ORIGINAL, SEASON_TO_DATE)
    raw.loc[holdout, "season"] = SEASON_TO_DATE
    raw = raw.loc[~holdout | raw.game_date.le("2026-12-19")]

    games, audit = clean_games(raw)
    results, history, predictions = evaluate(games)
    previous_cutoff = pd.Timestamp("2026-12-11")
    added = history.loc[history.game_date.gt(previous_cutoff)]
    report = {
        "mode": "demo",
        "provenance": {**provenance, "season_to_date": True},
        "audit": audit,
        "demo_refresh": {
            "previous_cutoff": previous_cutoff.date().isoformat(),
            "added_games": added.game_id.nunique(),
            "added_appearances": len(added),
        },
        **results,
    }
    write_games(root / "games.sqlite", games)
    save_run(root, report, history, predictions)
    load_run(root)


def build_bundled_demo(*, hosted: bool = False) -> None:
    from .pipeline import build

    destination = HOSTED_DEMO_BUNDLE if hosted else DEMO_BUNDLE
    with TemporaryDirectory(prefix=".pointsahead-demo-", dir=destination.parent) as directory:
        root = Path(directory)
        if hosted:
            _build_hosted_demo(root)
        else:
            build("demo", root)
        staged = root / destination.name
        with ZipFile(staged, "w", compression=ZIP_DEFLATED) as bundle:
            for name in (REPORT, *TABLES):
                bundle.write(root / name, arcname=name)
        load_bundled_demo(staged)
        staged.replace(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rebuild a PointsAhead synthetic demo bundle.")
    parser.add_argument("--hosted", action="store_true", help="rebuild the hosted season-to-date demo")
    build_bundled_demo(hosted=parser.parse_args().hosted)
