"""Run this module from the project root with python -m pointsahead."""

import argparse
from pathlib import Path
import sqlite3

from .modeling import METHODS
from .pipeline import NBA_OUTPUTS, build
from .refresh import ARCHIVE, protect_archive, refresh
from .refresh_audit import comparisons
from .sources import HOLDOUTS, ORIGINAL


def print_refresh(report: dict, reused: bool) -> None:
    source = report["provenance"]["files"][-1]
    summary, test = report["refresh"], report["test"]
    if reused:
        print("Reused verified archive. Comparisons below are from its original build.")
    print(f"Provider revision {source['revision']} | SHA-256 {source['sha256']}")
    print(f"Coverage {summary['status']} | {test['games']:,} games | "
          f"{test['appearances']:,} appearances | {test['all_players']:,} players")
    for label, change in comparisons(summary):
        delta = change["delta"]
        print(f"  vs {label} | {change['cutoff']} {change['revision'][:10]} | "
              f"{delta['games']:+,} games | {delta['appearances']:+,} appearances | "
              f"{delta['players']:+,} players | {delta['scored']:+,} scored | "
              f"{change['corrected_appearances']:,} corrected appearances")
    minutes = report["audit"]["seasons"][test["season"]]["minutes"]
    totals = minutes["as_supplied"]
    print(f"Team minutes | {totals['team_games_over_three_seconds']:,} of "
          f"{totals['team_games']:,} team-games off by >3s | largest {totals['max_seconds']:g}s")
    for row in minutes["discrepancies"]:
        print(f"  {row['date']}  {row['game_id']}  {row['team']}  "
              f"{row['difference_seconds']:+g}s vs {row['expected_minutes']} minutes")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate next-appearance scoring over three seasons.")
    parser.add_argument("mode", choices=["nba", "refresh", "demo", "csv"],
                        help="pinned NBA data, 2026-27 refresh, synthetic demo or local CSV")
    parser.add_argument("--csv", type=Path, help="path to an authorized game log in csv mode")
    parser.add_argument("--test-season", choices=HOLDOUTS,
                        help="NBA holdout only. Training and validation stay fixed.")
    parser.add_argument("--revision", help="full provider commit for refresh (default is latest)")
    parser.add_argument("--output", type=Path, help="custom run directory or parent archive for refresh")
    parser.add_argument("--cache", type=Path, default=Path("cache"), help="directory for verified NBA files")
    args = parser.parse_args()
    if (args.mode == "csv") != bool(args.csv):
        parser.error("Supply --csv PATH exactly when using csv mode.")
    if args.test_season and args.mode != "nba":
        parser.error("--test-season is available only in nba mode.")
    if args.revision is not None and args.mode != "refresh":
        parser.error("--revision is available only in refresh mode.")
    try:
        if args.mode == "refresh":
            root, report, reused = refresh(args.output or ARCHIVE, cache=args.cache, revision=args.revision)
        else:
            default = NBA_OUTPUTS[args.test_season or ORIGINAL] if args.mode == "nba" else Path("runs") / args.mode
            root = args.output or default
            protect_archive(root)
            if args.mode == "nba":
                protect_archive(args.cache)
            report = build(args.mode, root, cache=args.cache, csv_path=args.csv,
                           test_season=args.test_season)
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.exit(1, f"Could not build {args.mode} results. {exc}\n")

    print(f"{report['provenance']['label']} | {report['audit']['clean_rows']:,} clean appearances")
    for role in ("train", "validation", "test"):
        split = report[role]
        print(f"{role:10} {split['season']} | {split['n']:,} eligible | {split['warmups']:,} warmups")
        if role != "train":
            for method in METHODS:
                print(f"  {method:10} {split['mae'][method]:.6f} pts MAE   {split['delta'][method]:+.6f} vs baseline")
    test = report["test"]
    if report["provenance"].get("season_to_date"):
        print(f"Season-to-date snapshot through {test['end']}")
    if args.mode == "refresh":
        print_refresh(report, reused)
    print(f"Scored {test['first_scored_date']} through {test['last_scored_date']} "
          f"| {test['players']:,} players | {test['scored_games']:,} games")
    print("Lowest held-out MAE:", ", ".join(test["best"]))
    if "clock_minutes_check" in test:
        print("Sensitivity only, interpreting 2025-26 minutes as MM.SS:")
        check = test["clock_minutes_check"]
        for name in METHODS:
            print(f"  {name:10} {check['mae'][name]:.6f} pts MAE   {check['delta'][name]:+.6f} vs baseline")
    print(f"Results saved in {root}")


if __name__ == "__main__":
    main()
