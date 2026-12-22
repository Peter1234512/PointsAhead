# PointsAhead

**Can a model beat a player’s last five scores when forecasting their next NBA appearance?**

### [Open the live app →](https://pointsahead-aaw4jvtxplrdt3bkfjdvwr.streamlit.app/)

Browse every box score from the 2026–27 NBA regular season through December 20, 2026, with next-game scoring forecasts for each player. It runs in the browser with nothing to install.

[![PointsAhead player page showing Stephen Curry’s season averages, splits and forecasts](docs/player-view.png)](https://pointsahead-aaw4jvtxplrdt3bkfjdvwr.streamlit.app/)

**Both models beat the five-game average in both held-out seasons.** Linear regression had the smallest average miss. It reduced mean absolute error by 0.163 points in 2023–24 and 0.166 points in 2025–26. The later result amounts to a 3.46% improvement, with a remaining average miss of 4.647 points.

[Live app](https://pointsahead-aaw4jvtxplrdt3bkfjdvwr.streamlit.app/) · [Run locally](#run-locally) · [2026–27 season to date](#202627-season-to-date) · [Refresh on demand](#refresh-on-demand) · [Inspect a forecast](#inspect-a-forecast) · [Learning guide](LEARNING_GUIDE.md) · [Exercises](EXERCISES.md) · [Interview questions](INTERVIEW_PREP.md)

## At a glance

| | |
| --- | --- |
| **Prediction** | Points a player will score in their next regular-season appearance |
| **Methods** | Five-game average (baseline), linear regression and random forest |
| **Evaluation** | Whole-season holdouts: 2023–24, a 2025–26 replication and the 2026–27 season to date |
| **Result** | Linear regression lowers the average miss by about 0.16 points in every holdout. 2026–27: 4.631 vs 4.795 points MAE |
| **Data** | Pinned, checksum-verified NBA box scores. 2026–27 covers 9,259 appearances by 500 players across 421 games |
| **Stack** | Python 3.14 · pandas · scikit-learn · SQLite · Parquet · Altair · Streamlit · pytest · MCP |
| **Quality** | 103 automated tests: data validation, leakage, scoring, refreshes and the app itself |

## What this project demonstrates

- **Leakage-safe features.** Each forecast uses only games completed before tipoff. Tests change future scores and confirm that earlier forecasts stay fixed while later ones update.
- **Fair evaluation.** Model settings were fixed in advance. Whole seasons are held out, all three methods are scored on identical player-game keys, and the result is replicated on a second season.
- **Data integrity.** Downloads are pinned to provider commits and checked against published SHA-256 digests. Imports stop on duplicates, conflicting records, partial box scores or a provider rollback.
- **Reproducibility.** Every run saves a report with input hashes, package versions and file digests. A clean rebuild reproduces the published forecasts exactly.
- **A deployed product.** A Streamlit app with player pages, league leaderboards and a full stats table. It is tested with Streamlit’s app-testing framework and checked in a browser at desktop and phone widths.

## Live app

[Open the NBA player explorer](https://pointsahead-aaw4jvtxplrdt3bkfjdvwr.streamlit.app/). It holds every box score from the 2026–27 regular season through December 20, 2026: 9,259 appearances by 500 players across 421 games.

- **Player** shows per-game averages and season totals. It splits them into season, last 10, last 5, home and away. It charts actual points against the selected forecast and lists a full game log with links to the official box scores. Forecasts start once five appearances supply the required history.
- **League stats** ranks all 500 players by points, rebounds, assists, steals, blocks and three-pointers. A table of every counting stat and shooting percentage switches between per-game and season totals and filters by name, team and games played. Select a row to open that player.

[![League stats view with per-game leaders and a sortable table of every player](docs/league-stats.png)](https://pointsahead-aaw4jvtxplrdt3bkfjdvwr.streamlit.app/)

Choose **Synthetic demo** in the sidebar to replay a fictional season game by game, including the five scores behind each forecast.

## Results

All figures are in points. Mean absolute error (MAE) averages the size of each miss. **Δ = method MAE − baseline MAE** on identical player-game keys. Negative values favor the model. Calculations use unrounded predictions and weight each appearance equally.

| Method | 2023–24 MAE | 2023–24 Δ | 2025–26 MAE | 2025–26 Δ |
| --- | ---: | ---: | ---: | ---: |
| Previous five appearances | 4.806766 | 0.000000 | 4.813789 | 0.000000 |
| **Linear regression** | **4.643444** | **−0.163322** | **4.647321** | **−0.166468** |
| Random forest | 4.675614 | −0.131152 | 4.661660 | −0.152129 |

| Test season | Scored dates, inclusive | Scored appearances | Players scored | Games scored |
| --- | --- | ---: | ---: | ---: |
| Original · 2023–24 | Nov 2, 2023 – Apr 14, 2024 | 23,321 | 533 | 1,161 |
| Replication · 2025–26 | Oct 30, 2025 – Apr 12, 2026 | 23,802 | 538 | 1,159 |

The original run reproduced every stored player-game key and forecast exactly. A separate verification fit one pair of estimators on the original 46,072 rows and reproduced all unrounded forecasts in both seasons. The two holdouts share training data. Each starts with empty player histories. No game from 2023–24 or 2024–25 contributes to the 2025–26 forecasts.

## Run locally

Use the project root and Python 3.14. The pinned environment was tested with Python 3.14.7 on macOS. The commands below use a macOS or Linux shell.

```sh
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pointsahead nba
.venv/bin/python -m pytest -q
.venv/bin/python -m streamlit run app.py --server.port 8501
```

Open [PointsAhead on this computer](http://127.0.0.1:8501). Stop the server with Ctrl+C. If the environment and run already exist, only the last command is needed. The first NBA build downloads three pinned files, then verifies their checksums on every reuse. The app reads saved forecasts. Changing a filter never trains a model.

### Repeat the later test

The default `nba` command still evaluates 2023–24 in `runs/nba/`. To run 2025–26 separately and inspect it on [port 8503](http://127.0.0.1:8503), use the following commands.

```sh
.venv/bin/python -m pointsahead nba --test-season 2025-26
POINTSAHEAD_RUN=runs/nba-2025-26 .venv/bin/python -m streamlit run app.py --server.port 8503
```

The replication reads only 2021–22, 2022–23 and 2025–26. It writes a separate database, report, player history and predictions under `runs/nba-2025-26/`. Use the default output locations to keep both runs. The same model settings apply to both runs. Completed appearances update that player’s subsequent inputs within the season. No test result changes the fitted models.

### 2026–27 season to date

Build the separate NBA snapshot for games the provider recorded through December 18, 2026. The pin keeps this run reproducible as more games are played. The dashboard shows the snapshot cutoff.

```sh
.venv/bin/python -m pointsahead nba --test-season 2026-27
POINTSAHEAD_RUN=runs/nba-2026-27 .venv/bin/python -m streamlit run app.py --server.port 8504
```

Open [the season-to-date dashboard](http://127.0.0.1:8504). The file covers October 20 through December 18, with 8,975 appearances by 499 players across 407 games. It uses the original 2021–22 and 2022–23 fitting data. After the five-appearance warmup, all three methods scored the same 6,610 appearances by 444 players across 337 games, from October 30 through December 18.

| Method | Season-to-date MAE | Difference from baseline |
| --- | ---: | ---: |
| Previous five appearances | 4.802421 | 0.000000 |
| Linear regression | 4.634342 | −0.168078 |
| Random forest | 4.640111 | −0.162309 |

The file uses decimal minutes as supplied. Six of the 814 team-game minute totals differ from the expected regulation or overtime total by more than three seconds, with a largest discrepancy of 8 minutes 53 seconds. Treat the results as preliminary and the coverage as provider-reported. [Pinned dataset card](https://huggingface.co/datasets/cbratkovics/nba-game-logs/blob/81a904679f97e29089ccba82cb2b2e933438a10f/README.md) · [File metadata](https://huggingface.co/api/datasets/cbratkovics/nba-game-logs/tree/81a904679f97e29089ccba82cb2b2e933438a10f/game_logs)

### Refresh on demand

Run this command whenever you want to check for more 2026–27 regular-season games.

```sh
.venv/bin/python -m pointsahead refresh
```

**December 19 check.** The provider still covered games through December 18. The new archive contained the same 407 games, 8,975 appearances, 499 players and 6,610 scored appearances. There were no corrections. Every forecast matched the frozen snapshot exactly. The [provider’s file metadata](https://huggingface.co/api/datasets/cbratkovics/nba-game-logs/tree/81a904679f97e29089ccba82cb2b2e933438a10f/game_logs) matched the downloaded 169,347 bytes and SHA-256 `72308d35c8d6db003496725b89a487b50b28bc7d49f6716adf883a9726eb40d7`.

**December 22 check.** The provider’s latest revision, `42abd6cf5293f5a6595345dc159bae2ff7de65ad`, covers games through December 20. Compared with the December 19 snapshot, it adds 10 games, 205 appearances, 1 player and 201 scored appearances, with no corrections. The [file metadata](https://huggingface.co/api/datasets/cbratkovics/nba-game-logs/tree/42abd6cf5293f5a6595345dc159bae2ff7de65ad/game_logs) matched the downloaded 173,734 bytes and SHA-256 `31b8cba4048e5ba0fe9f88a00842605e4c32a823e5bc468a12b7dd9becf70ebb`. The same six team totals remain flagged, now out of 842 team-games. December 21 games were not yet in the provider’s file.

The command resolves the current dataset commit once, then uses that full revision for both the file listing and download. It checks the size and SHA-256 against the provider’s Git LFS metadata before reading the file. The verified raw season, SQLite database, predictions, history and report go in `runs/refresh-2026-27/<revision>/`. The December 18 cache and the three pinned NBA outputs stay separate. The fitting seasons, features and settings stay fixed. Only completed appearances update each player’s history.

The terminal, dashboard and `report.json` compare coverage with December 18 and the previous accepted snapshot in that archive. The first refresh uses December 18 for both comparisons. A correction to an existing appearance is counted separately. The cutoff is the latest game date in the file. A provider update can arrive without advancing it.

The minutes audit flags team totals more than three seconds from 240 minutes plus 25 per inferred overtime. Signed differences are supplied minus expected. On December 19 the six flags across 814 team-games were CHA −198s, IND −314s, HOU −533s, SAN −306s, WAS −248s and DEN +4s. The dashboard’s **Refresh** panel and `audit.seasons.2026-27.minutes.discrepancies` list the games and dates. The model keeps the supplied minutes.

An older cutoff, lost or reassigned appearances, invalid season or schedule, implausible game totals, or failed integrity check stops the build before a new revision is saved. Both sides must agree on overtime and each total must be within 12½ minutes of the inferred total. These checks can catch partial box scores but cannot prove the provider included every game.

To verify an archived revision offline and inspect it on [port 8505](http://127.0.0.1:8505), use the revision printed by the command. This example opens the December 19 check.

```sh
revision=81a904679f97e29089ccba82cb2b2e933438a10f
.venv/bin/python -m pointsahead refresh --revision "$revision"
POINTSAHEAD_RUN="runs/refresh-2026-27/$revision" .venv/bin/python -m streamlit run app.py --server.port 8505
```

Checking the same revision again verifies and reuses the archive. Its report retains the comparisons made when it was built. An explicit replay of an older saved revision leaves the latest run in place. To build from a specific provider revision again, supply `--revision` and a new archive parent with `--output`. This needs network access. Refreshes run only when invoked from the terminal.

The public dashboard opens the December 22 check. It covers 9,259 appearances across 421 games, including 6,889 evaluated appearances by 444 players. Linear regression scores 4.631051 points MAE (Δ −0.164072), the random forest 4.635634 (Δ −0.159489) and the five-game average 4.795123.

The published file `pointsahead/nba_player_season.json.gz` stores each appearance’s team, opponent, venue, playing time in seconds, the 16 counting stats the provider supplies and the three pregame forecasts. The export reads the verified provider file inside the refresh archive. It stops if any appearance is missing or if points or minutes disagree with the saved run. It also stops if a box score is internally inconsistent: points must equal 2 × FGM + 3PM + FTM, rebounds must equal offensive plus defensive, and makes cannot exceed attempts. To reproduce it, run the following commands. Replace the revision with a later accepted refresh to prepare a newer snapshot. Merging the updated file into `main` updates the hosted view.

```sh
revision=42abd6cf5293f5a6595345dc159bae2ff7de65ad
.venv/bin/python -m pointsahead refresh --revision "$revision"
.venv/bin/python -m pointsahead.public_season "runs/refresh-2026-27/$revision"
```

### Offline demo

After installing dependencies, these commands use only invented data. The demo has its own output directory, eight fictional players and a visible synthetic-data warning.

```sh
.venv/bin/python -m pointsahead demo
POINTSAHEAD_RUN=runs/demo .venv/bin/python -m streamlit run app.py --server.port 8502
```

Open [the synthetic demo](http://127.0.0.1:8502). Its scores are useful for testing only. A failed NBA download produces an error and never substitutes demo data.

On the hosted dashboard, choose **Synthetic demo** in the **Dataset** sidebar to try the detailed replay with eight invented players and a demo refresh comparison. Use `python -m pointsahead.snapshots --hosted` to rebuild this bundle and `python -m pointsahead.snapshots` to rebuild the standard offline demo. Select a saved local run with `POINTSAHEAD_RUN`. An explicitly configured missing run shows an error.

### Authorized local CSV

Use a UTF-8 file containing exactly three chronologically ordered, non-overlapping regular seasons. Rows can arrive in any order. Additional columns are ignored. A fictional row illustrates the required header and formats.

```csv
player_id,game_id,game_date,season,player_name,team,minutes,pts
007,00001,2023-11-10,2023-24,Avery Finch,SUN,22:30,0
```

Use stable textual IDs, a globally unique game ID shared by all players in the same game, ISO dates and seasons in `YYYY-YY` format. Minutes may be decimal or `MM:SS`, with at most 90 minutes. Points must be whole numbers from 0 to 150. These bounds are import checks. A player who logged minutes and scored zero counts. Zero minutes or an explicit `DNP` with blank or zero points counts as a missed appearance. Missing targets are never imputed. Exact duplicates collapse. Contradictory records or an ambiguous same-player date stop the import.

Save the authorized file as `data/games.csv`. Each season must contain at least one player with six appearances. The earliest season trains the models, the middle season validates them and the latest tests them.

```sh
.venv/bin/python -m pointsahead csv --csv data/games.csv
POINTSAHEAD_RUN=runs/csv .venv/bin/python -m streamlit run app.py --server.port 8502
```

## Local MCP server

The read-only MCP server offers `get_run_summary`, `find_players`, and `get_next_appearance_forecast`. It reads the same saved run or bundled demo as the dashboard. Forecasts use the last completed game as of the supplied date.

```sh
python3.14 -m venv .venv-mcp
.venv-mcp/bin/python -m pip install -r requirements-mcp.txt
codex mcp add pointsahead -- "$PWD/.venv-mcp/bin/python" "$PWD/mcp_server.py"
```

Run those commands from the repo root. To use an existing NBA snapshot in Codex, give `codex mcp add` the option `--env POINTSAHEAD_RUN=/absolute/path/to/the/run` before `--`. A local client launches the server over standard input and output. The Streamlit deployment serves the dashboard.

## Inspect a forecast

1. Select **Stephen Curry** and **Linear regression** in the NBA dashboard. Keep the entire date range. The player chart covers 69 forecasts with a 7.45-point MAE. The top row stays fixed on the full experiment.
2. In **Game replay**, select **April 12, 2024**. Add the five preceding point totals shown in the dashboard and divide by five. The baseline is 23.00. The linear forecast is 24.75. The actual score was 33, giving an 8.25-point miss for the model.
3. In **Next appearance**, set the cutoff to **April 11, 2024**. The saved next-appearance estimate is also 24.75. The same player history was available at both moments. The cutoff is independent of the chart range.
4. Open **Error log** and sort by a column heading. Inspect the largest misses to see what the overall mean hides. On a phone, scroll the table horizontally for more columns.

## How it works

```text
Pinned season files, local CSV or synthetic generator
             ↓
Validate rows → SQLite snapshot → split by whole season
             ↓
Sort within player and season → shift → rolling and season features
             ↓
Five-game average  ·  Linear regression  ·  Random forest
             ↓
Check identical keys → score → save report, replay and as-of estimates
             ↓
Streamlit reads the saved run and filters it locally
```

| Role | Season | Appearances | Fewer than five earlier games | Eligible |
| --- | --- | ---: | ---: | ---: |
| Train | 2021–22 | 25,826 | 2,826 | 23,000 |
| Validate | 2022–23 | 25,687 | 2,615 | 23,072 |
| Original test | 2023–24 | 26,095 | 2,774 | 23,321 |
| Replication test | 2025–26 | 26,648 | 2,846 | 23,802 |

The original three-file run has 77,608 appearances and 816 distinct players. The replication has 78,161 appearances and 959 distinct players. These counts overlap because both runs reuse the first two seasons. The provider already excluded non-participants. Each player’s first five appearances supply history and are excluded from scoring. A trade preserves history, while a new season resets it.

Both regressors use last-game points, five-game averages of points and minutes, the population standard deviation of those five scores and the scoring average over all earlier appearances this season. The forest uses 64 trees, a maximum depth of 10, at least 20 samples per leaf and seed 42. Settings were fixed in advance. After validation, both models were refit once on 46,072 eligible rows through April 9, 2023. Their parameters then stayed fixed. Each completed test game could inform the player’s next forecast.

### Reproduce the comparison

The command `.venv/bin/python -m pointsahead nba` rebuilds everything under `runs/nba/`. The same file layout applies to `demo` and `csv`.

| Local file | What to inspect |
| --- | --- |
| `games.sqlite` | Clean appearances and the player-history index |
| `history.parquet` | All test appearances, including warmups, and postgame estimates for the next appearance |
| `predictions.parquet` | Eligible rows with five inputs, actual points, three forecasts and absolute errors |
| `report.json` | Sources, retrieval timestamps, input hashes, rejection counts, splits, settings, versions, MAEs and file hashes |

After building both NBA runs, recompute the scores from their saved rows.

```sh
.venv/bin/python - <<'PY'
from pathlib import Path
import json, math
import pandas as pd
for root in (Path("runs/nba"), Path("runs/nba-2025-26")):
    test = json.loads((root / "report.json").read_text())["test"]
    rows = pd.read_parquet(root / "predictions.parquet")
    assert len(rows) == test["n"] and not rows.duplicated(["player_id", "game_id"]).any()
    assert rows.season.eq(test["season"]).all()
    base = (rows.pts - rows.baseline).abs().mean()
    for name in ("baseline", "linear", "forest"):
        assert rows[name].notna().all()
        mae = (rows.pts - rows[name]).abs().mean()
        assert math.isclose(mae, test["mae"][name])
        assert math.isclose(mae - base, test["delta"][name], abs_tol=1e-12)
        print(test["season"], name, f"{mae:.6f}", f"{mae-base:+.6f}")
PY
```

The dashboard rejects missing, stale or inconsistent run files. Rerun the matching build command after changes to the processing code. Run one build at a time per output directory. If publication of the run files is interrupted, rerun the build to restore a consistent snapshot. If a cache digest fails, move the named file aside and rebuild with network access. A fresh installation without saved results reproduced both NBA and demo forecasts exactly. The offline suite covers both fitting stages, current and future outcome mutations, score alignment, separate output paths, input conflicts and dashboard interactions.

## Data and limits

The [pinned dataset card](https://huggingface.co/datasets/cbratkovics/nba-game-logs/blob/903ea37d263855a76cc4ceec93f4439aab79b114/README.md) identifies [Eoin Moore’s box scores](https://www.kaggle.com/datasets/eoinamoore/historical-nba-data-and-player-box-scores) as upstream. The publisher describes personal, non-commercial portfolio use. The CC0 label covers packaging and does not override underlying NBA terms. Each evaluation uses three seasons. Refreshes also read the pinned December 18 file to audit coverage. The hosted explorer republishes the 2026–27 box scores for that personal, non-commercial portfolio use. Keep other source records and generated data local.

### Source and coverage audit

The [2025–26 raw Parquet file](https://huggingface.co/datasets/cbratkovics/nba-game-logs/resolve/903ea37d263855a76cc4ceec93f4439aab79b114/game_logs/game_logs_2025-26.parquet) uses the same revision as the original run, `903ea37d263855a76cc4ceec93f4439aab79b114`. Its 445,819 bytes matched the [published SHA-256](https://huggingface.co/api/datasets/cbratkovics/nba-game-logs/tree/903ea37d263855a76cc4ceec93f4439aab79b114/game_logs), `2119a573915ebcd548a290e9d2d9c509921adb85b7e01e570908f423d60cb3a3`. The loader verifies every file before decoding it, including cached copies. See `provenance.files` and `audit.seasons` in each report.

| Raw holdout | Dates in file | Rows before / after cleaning | Players | Games |
| --- | --- | ---: | ---: | ---: |
| 2023–24 | Oct 24, 2023 – Apr 14, 2024 | 26,095 / 26,095 | 570 | 1,230 |
| 2025–26 | Oct 21, 2025 – Apr 12, 2026 | 26,648 / 26,648 | 582 | 1,230 |

Every completed season used in the historical tests had 30 teams playing 82 games apiece, two teams per game and regular-season IDs. There were no duplicate player-game keys, ambiguous player dates or cleaning losses. The later file retained 2,939 scoreless appearances. All 44 players with at most five appearances in that season lacked enough history for a scored forecast. These checks show no game-level gaps in the historical runs, though they cannot prove every individual appearance was recorded. The provider lists seven missing games in 2024–25, which the runs exclude.

### Why the minutes field matters

The original files contain whole numbers of minutes. In 2025–26, 26,204 rows have fractional values that appear to encode minutes and seconds. For example, `12.30` may mean 12 minutes 30 seconds. The published schema does not resolve the ambiguity. Across 2,460 team-games, treating the digits after the decimal as seconds brings every team total within three seconds of 240 regulation player-minutes plus 25 per overtime. The average absolute discrepancy falls from 2.141 to 0.003 minutes.

The main table and dashboard keep the original numeric interpretation. A separate check changes only the 2025–26 minute inputs, converts the 77 values ending in `.60` to the next minute and reuses the fitted models and keys. Baseline MAE stays at 4.813789. Linear regression scores 4.648242 (Δ −0.165547) and the forest scores 4.663587 (Δ −0.150201). The ranking holds. These secondary metrics are in `test.clock_minutes_check`. No team total enters a forecast.

### Interpretation

- This is an end-of-day historical replay. It cannot confirm a fixture, predict participation or account for breaking injury news. The last postgame estimate of a season is hypothetical. It never carries into the next season.
- The same ranking in two historical holdouts gives limited evidence about future seasons. Player appearances share game conditions and overlapping windows. The observed improvement is small, and no significance claim is made.
- The linear estimator can produce fractional or out-of-range values. Predictions are scored without clipping or rounding. Neither model supplies an uncertainty interval.
- The dashboard reads saved forecasts. Local NBA runs provide the full replay from your files. The public NBA explorer publishes every 2026–27 box score with its predictions, plus links to the official game pages.

**AI assistance** — Codex and Claude Code helped design and implement the pipeline, tests, dashboard and study materials. Claude Code added the full box-score explorer. The reported scores come from running the code on the pinned inputs. The [practice lab](EXERCISES.md) includes an independent extension for checking understanding.
