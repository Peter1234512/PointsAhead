"""Verify discovery and calls through the real standard-I/O transport."""

import asyncio
from pathlib import Path
from shutil import copy2, copytree, ignore_patterns
import sys

import pytest

mcp = pytest.importorskip("mcp")
from mcp.client.stdio import stdio_client

SERVER = Path(__file__).resolve().parents[1] / "mcp_server.py"


def test_read_only_tools_from_outside_project(tmp_path):
    # Exercise a clean installation even when the developer has personal NBA runs.
    checkout = tmp_path / "project"
    copytree(SERVER.parent / "pointsahead", checkout / "pointsahead",
             ignore=ignore_patterns("__pycache__"))
    server = copy2(SERVER, checkout)

    async def check():
        config = mcp.StdioServerParameters(
            command=sys.executable,
            args=[str(server)],
            cwd=tmp_path,
        )
        async with stdio_client(config) as (reader, writer):
            async with mcp.ClientSession(reader, writer) as session:
                await session.initialize()
                tools = (await session.list_tools()).tools
                assert {tool.name for tool in tools} == {
                    "get_run_summary", "find_players", "get_next_appearance_forecast"
                }
                assert all(tool.annotations.readOnlyHint for tool in tools)

                summary = await session.call_tool("get_run_summary", {})
                assert not summary.isError
                assert summary.structuredContent["synthetic"]
                assert summary.structuredContent["evaluated_appearances"] == 248

                players = await session.call_tool("find_players", {"query": "Finch"})
                assert not players.isError
                player = players.structuredContent["players"][0]
                forecast = await session.call_tool("get_next_appearance_forecast", {
                    "player_id": player["player_id"],
                    "as_of": summary.structuredContent["last_game"],
                })
                assert not forecast.isError
                assert forecast.structuredContent["synthetic"]
                assert set(forecast.structuredContent["forecast_points"]) == {
                    "baseline", "linear", "forest"
                }

                out_of_range = await session.call_tool("get_next_appearance_forecast", {
                    "player_id": player["player_id"], "as_of": "1900-01-01"
                })
                assert out_of_range.isError

    async def run():
        await asyncio.wait_for(check(), timeout=30)

    asyncio.run(run())
