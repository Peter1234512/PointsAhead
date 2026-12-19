"""Run this module from the project root with python -m pointsahead."""

import argparse
from pathlib import Path
import sqlite3

from .modeling import METHODS
from .pipeline import build


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate next-appearance scoring over three seasons.")
    parser.add_argument("mode", choices=["nba", "demo", "csv"], help="pinned data, synthetic demo or local CSV")
    parser.add_argument("--csv", type=Path, help="path to an authorized game log in csv mode")
    parser.add_argument("--output", type=Path, help="run directory (default runs/MODE)")
    parser.add_argument("--cache", type=Path, default=Path("cache"), help="directory for verified NBA files")
    args = parser.parse_args()
    if (args.mode == "csv") != bool(args.csv):
        parser.error("Supply --csv PATH exactly when using csv mode.")
    root = args.output or Path("runs") / args.mode
    try:
        report = build(args.mode, root, cache=args.cache, csv_path=args.csv)
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.exit(1, f"Could not build {args.mode} results. {exc}\n")

    print(f"{report['provenance']['label']} | {report['audit']['clean_rows']:,} clean appearances")
    for role in ("train", "validation", "test"):
        split = report[role]
        print(f"{role:10} {split['season']} | {split['n']:,} eligible | {split['warmups']:,} warmups")
        if role != "train":
            for method in METHODS:
                print(f"  {method:10} {split['mae'][method]:.6f} pts MAE   {split['delta'][method]:+.6f} vs baseline")
    print("Lowest held-out MAE:", ", ".join(report["test"]["best"]))
    print(f"Results saved in {root}")


if __name__ == "__main__":
    main()
