"""Read-only PointsAhead tools for a local MCP client."""

from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import Field

from pointsahead.artifacts import load_run, run_token
from pointsahead.snapshots import DEMO_BUNDLE, load_bundled_demo, selected_run

mcp = FastMCP("PointsAhead")


@lru_cache(maxsize=1)
def _load_snapshot(root: Path | None, version: str):
    if root is None:
        return load_bundled_demo()
    return load_run(root)


def _snapshot():
    root = selected_run()
    version = str(DEMO_BUNDLE.stat().st_mtime_ns) if root is None else run_token(root)
    return _load_snapshot(root, version)


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
def get_run_summary() -> dict[str, Any]:
    """Describe the dataset, coverage, and held-out model errors in points."""
    report, _, _ = _snapshot()
    test = report["test"]
    return {
        "dataset": report["provenance"]["label"],
        "synthetic": report["mode"] == "demo",
        "season": test["season"],
        "first_game": test["start"],
        "last_game": test["end"],
        "training_cutoff": report["training_cutoff"],
        "evaluated_appearances": test["n"],
        "mae_points": test["mae"],
    }


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
def find_players(query: Annotated[str, Field(min_length=1, max_length=80)],
                 limit: Annotated[int, Field(ge=1, le=25)] = 10) -> dict[str, Any]:
    """Find player IDs by a case-insensitive name search in the saved season."""
    query = query.strip()
    if not query:
        raise ValueError("Enter part of a player's name.")
    report, history, _ = _snapshot()
    players = history.drop_duplicates("player_id", keep="last")
    players = players[players.player_name.str.contains(query, case=False, regex=False)]
    players = players.sort_values(["player_name", "player_id"]).head(limit)
    return {
        "dataset": report["provenance"]["label"],
        "players": players[["player_id", "player_name"]].to_dict("records"),
    }


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
def get_next_appearance_forecast(player_id: Annotated[str, Field(min_length=1, max_length=80)],
                                 as_of: date) -> dict[str, Any]:
    """Read the estimate after the last completed appearance through an ISO date."""
    report, history, _ = _snapshot()
    test = report["test"]
    if not date.fromisoformat(test["start"]) <= as_of <= date.fromisoformat(test["end"]):
        raise ValueError(f"Choose a date from {test['start']} through {test['end']}.")
    games = history[history.player_id == player_id].sort_values("game_date")
    if games.empty:
        raise ValueError("Unknown player ID. Use find_players to look it up.")
    completed = games[games.game_date <= pd.Timestamp(as_of)]
    if len(completed) < 5:
        raise ValueError("The player needs five completed appearances by that date.")
    latest = completed.iloc[-1]
    return {
        "dataset": report["provenance"]["label"],
        "synthetic": report["mode"] == "demo",
        "player": latest.player_name,
        "as_of": as_of.isoformat(),
        "last_completed_game": latest.game_date.date().isoformat(),
        "forecast_points": {
            method: round(float(latest[f"next_{method}"]), 3)
            for method in ("baseline", "linear", "forest")
        },
        "assumption": "The player appears again in this season. This is a saved model estimate.",
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")
