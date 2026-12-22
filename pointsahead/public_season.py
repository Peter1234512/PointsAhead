"""Export every player's season box scores and model outputs from a verified NBA refresh."""

import argparse
import gzip
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .artifacts import load_run

PUBLIC_SEASON = Path(__file__).with_name("nba_player_season.json.gz")
# Counting stats exactly as the provider supplies them for each appearance.
STATS = ("pts", "reb", "oreb", "dreb", "ast", "stl", "blk", "tov", "pf",
         "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "plus_minus")
CONTEXT = ("opponent", "home")
GAME_FIELDS = ("game_date", "game_id", "team", *CONTEXT, "seconds", *STATS,
               "baseline", "linear", "forest")


def box_scores(root: Path, report: dict, history: pd.DataFrame) -> pd.DataFrame:
    """Attach the verified provider box score to every appearance in the saved history."""
    from . import provider

    pin = report["provenance"]["files"][-1]
    path = root / provider.NAME
    if "refresh" not in report or not path.is_file():
        raise ValueError("Select an accepted refresh archive. It keeps the verified provider file.")
    payload = path.read_bytes()
    provider.verify_payload(pin, payload)
    try:
        raw = pd.read_parquet(BytesIO(payload),
                              columns=["player_id", "game_id", "minutes", *CONTEXT, *STATS])
    except (ValueError, KeyError, OSError) as exc:
        raise ValueError("The provider file lacks the box-score columns this export needs.") from exc
    raw["player_id"] = raw.player_id.astype("string")
    raw["game_id"] = raw.game_id.astype("string")
    games = history.merge(raw, how="left", on=["player_id", "game_id"], suffixes=("", "_box"),
                          validate="one_to_one", indicator=True)
    if len(raw) != len(history) or not games.pop("_merge").eq("both").all():
        raise ValueError("Provider box scores and the saved history cover different appearances.")
    if not games.pts.eq(games.pts_box).all() or not np.allclose(games.minutes, games.minutes_box,
                                                                  atol=1e-9, rtol=0):
        raise ValueError("Provider box scores disagree with the saved points or minutes.")
    seconds = games.minutes * 60
    if not np.allclose(seconds, seconds.round(), atol=1e-6, rtol=0):
        raise ValueError("Expected playing time in whole seconds.")
    shooting = (games.fgm <= games.fga) & (games.fg3m <= games.fg3a) & (games.ftm <= games.fta)
    if (not shooting.all() or not games.reb.eq(games.oreb + games.dreb).all()
            or not games.pts.eq(2 * games.fgm + games.fg3m + games.ftm).all()):
        raise ValueError("A box score is internally inconsistent. Check the provider revision.")
    return games.drop(columns=["pts_box", "minutes_box"]).assign(seconds=seconds.round().astype(int))


def summarize(root: Path) -> dict:
    from .modeling import METHODS

    report, history, predictions = load_run(root)
    if report["mode"] != "nba" or not report["provenance"].get("season_to_date"):
        raise ValueError("Select a verified NBA season-to-date run.")
    test = report["test"]
    scored = predictions.groupby("player_id")
    games = box_scores(root, report, history).merge(
        predictions[["player_id", "game_id", *METHODS]], how="left",
        on=["player_id", "game_id"], validate="one_to_one",
    ).sort_values(["player_id", "game_date"])
    players = []
    for player_id, rows in games.groupby("player_id"):
        last = rows.iloc[-1]
        mae = None
        if player_id in scored.groups:
            scores = scored.get_group(player_id)
            mae = {m: float(scores[f"{m}_error"].mean()) for m in METHODS}
        log = rows.assign(game_date=rows.game_date.dt.strftime("%Y-%m-%d"))[list(GAME_FIELDS)]
        log = log.astype(object).where(log.notna(), None)
        players.append({
            "id": player_id, "name": last.player_name, "team": last.team,
            "appearances": len(rows), "points_per_game": float(rows.pts.mean()),
            "minutes_per_game": float(rows.minutes.mean()),
            "last_appearance": last.game_date.date().isoformat(),
            "next": {m: float(last[f"next_{m}"]) for m in METHODS} if len(rows) >= 5 else None,
            "mae": mae,
            "games": [{k: (v.item() if hasattr(v, "item") else v) for k, v in record.items()}
                      for record in log.to_dict("records")],
        })
    pin = report["provenance"]["files"][-1]
    return {
        "mode": "nba", "provenance": {"season_to_date": True},
        "revision": pin["revision"], "retrieved_at": pin["retrieved_at"],
        "refresh": {key: report["refresh"][key] for key in ("status", "cutoff")},
        "stats": list(STATS),
        "test": {k: test[k] for k in (
            "season", "start", "end", "first_scored_date", "last_scored_date",
            "n", "players", "games", "appearances", "all_players", "mae", "delta",
        )},
        "players": sorted(players, key=lambda p: (p["name"], p["id"])),
    }


def load_public_season() -> dict:
    return json.loads(gzip.decompress(PUBLIC_SEASON.read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    data = summarize(parser.parse_args().run)
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    PUBLIC_SEASON.write_bytes(gzip.compress(payload.encode(), mtime=0))
