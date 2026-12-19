"""Local experiment files. The dashboard can read them without loading an estimator."""

from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

FILES = ("games.sqlite", "history.parquet", "predictions.parquet")
REPORT = "report.json"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def code_id() -> str:
    # A changed feature definition must not be displayed with last week's results.
    modules = ("data", "sources", "features", "modeling", "pipeline", "artifacts", "nba")
    hashes = [digest(Path(__file__).with_name(module + ".py")) for module in modules]
    return sha256("".join(hashes).encode()).hexdigest()


def run_token(root: Path) -> str:
    """Invalidate Streamlit's cache on a rebuild or an edit to a required file."""
    stamps = []
    for name in (*FILES, REPORT):
        stat = (root / name).stat()
        stamps.append((stat.st_mtime_ns, stat.st_size, stat.st_ino))
    return f"{root.resolve()}-{stamps}-{code_id()}"


def save_run(root: Path, report: dict, history: pd.DataFrame, predictions: pd.DataFrame) -> None:
    for name, frame in [("history", history), ("predictions", predictions)]:
        frame.assign(data_mode=report["provenance"]["label"]).to_parquet(
            root / f"{name}.parquet", index=False
        )
    report["digests"] = {name: digest(root / name) for name in FILES}
    report["code_id"] = code_id()
    (root / REPORT).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_run(root: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Detect stale or mixed runs before showing any metrics."""
    report = json.loads((root / REPORT).read_text(encoding="utf-8"))
    try:
        if report["code_id"] != code_id():
            raise ValueError("Processing code has changed. Rebuild the results.")
        for name in FILES:
            if digest(root / name) != report["digests"][name]:
                raise ValueError(f"{name} changed since evaluation. Rebuild this run.")
        history = pd.read_parquet(root / "history.parquet")
        predictions = pd.read_parquet(root / "predictions.parquet")
        test = report["test"]
        coverage = {
            "n": len(predictions), "appearances": len(history),
            "players": predictions.player_id.nunique(),
            "scored_games": predictions.game_id.nunique(),
            "start": history.game_date.min().date().isoformat(),
            "end": history.game_date.max().date().isoformat(),
            "first_scored_date": predictions.game_date.min().date().isoformat(),
            "last_scored_date": predictions.game_date.max().date().isoformat(),
        }
        if (any(test[key] != value for key, value in coverage.items())
                or report["mode"] != report["provenance"]["mode"]
                or report["mode"] not in {"demo", "nba", "csv"}
                or report["training_cutoff"] != report["validation"]["end"]
                or report["training_cutoff"] >= test["start"]
                or not predictions.data_mode.eq(report["provenance"]["label"]).all()
                or not history.season.eq(test["season"]).all()):
            raise ValueError("Run metadata does not match the saved season.")
        # A postgame estimate must equal the next pregame estimate for that player.
        previous = history.groupby("player_id")[["next_baseline", "next_linear", "next_forest"]].shift()
        ready = previous.next_baseline.notna()
        keys = ["player_id", "game_id"]
        if not history.loc[ready, keys].reset_index(drop=True).equals(predictions[keys]):
            raise ValueError("The saved forecast keys disagree with player history.")
        for name in ("baseline", "linear", "forest"):
            if not np.allclose(previous.loc[ready, "next_" + name], predictions[name],
                               atol=1e-8, rtol=0):
                raise ValueError("The as-of forecasts disagree with the game replay.")
            errors = (predictions.pts - predictions[name]).abs()
            if not np.allclose(errors, predictions[name + "_error"], atol=1e-10, rtol=0):
                raise ValueError("The saved absolute errors do not match the predictions.")
            actual = errors.mean()
            if not np.isclose(actual, test["mae"][name], atol=1e-10, rtol=0):
                raise ValueError("Saved forecasts disagree with the report.")
            if not np.isclose(actual - test["mae"]["baseline"], test["delta"][name]):
                raise ValueError("The reported baseline difference is inconsistent.")
        return report, history, predictions
    except (KeyError, TypeError, AttributeError, IndexError) as exc:
        raise ValueError("Incomplete run metadata. Rebuild this run.") from exc
