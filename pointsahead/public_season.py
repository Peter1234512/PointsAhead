"""Export player season summaries and model outputs from a verified local NBA run."""

import argparse
import gzip
import json
from pathlib import Path

from .artifacts import load_run

PUBLIC_SEASON = Path(__file__).with_name("nba_player_season.json.gz")


def summarize(root: Path) -> dict:
    from .modeling import METHODS

    report, history, predictions = load_run(root)
    if report["mode"] != "nba" or not report["provenance"].get("season_to_date"):
        raise ValueError("Select a verified NBA season-to-date run.")
    test = report["test"]
    scored = predictions.groupby("player_id")
    schedule = history[["player_id", "game_id", "game_date"]].merge(
        predictions[["player_id", "game_id", *METHODS]], how="left",
        on=["player_id", "game_id"], validate="one_to_one",
    ).sort_values("game_date")
    schedule["game_date"] = schedule.game_date.dt.strftime("%Y-%m-%d")
    player_games = schedule.drop(columns="player_id").groupby(schedule.player_id)
    players = []
    for player_id, games in history.sort_values("game_date").groupby("player_id"):
        last = games.iloc[-1]
        mae = None
        if player_id in scored.groups:
            rows = scored.get_group(player_id)
            mae = {m: float(rows[f"{m}_error"].mean()) for m in METHODS}
        log = player_games.get_group(player_id)
        players.append({
            "id": player_id, "name": last.player_name, "team": last.team,
            "appearances": len(games), "points_per_game": float(games.pts.mean()),
            "minutes_per_game": float(games.minutes.mean()),
            "last_appearance": last.game_date.date().isoformat(),
            "next": {m: float(last[f"next_{m}"]) for m in METHODS} if len(games) >= 5 else None,
            "mae": mae, "games": log.astype(object).where(log.notna(), None).to_dict("records"),
        })
    return {
        "mode": "nba", "provenance": {"season_to_date": True},
        "revision": report["provenance"]["files"][-1]["revision"],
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
