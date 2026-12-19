# PointsAhead

**Can a model beat a player’s last five scores when forecasting their next NBA appearance?**

Yes, in this historical replay. Linear regression reduced the average miss by **0.163 points (3.4%)** relative to the five-game average. It still missed by **4.643 points** per appearance on average. The dashboard lets you trace an individual prediction back to the earlier games behind it.

[Run locally](#run-locally) · [Inspect a forecast](#inspect-a-forecast) · [Learning guide](LEARNING_GUIDE.md) · [Exercises](EXERCISES.md) · [Interview questions](INTERVIEW_PREP.md)

## Results

The local pipeline and Streamlit dashboard are working. All three methods scored the same **23,321 player appearances** by **533 players** across 1,161 games from November 2, 2023 through April 14, 2024. The forecast assumes the player takes the court.

| Method | Validation MAE | Test MAE | Test difference from baseline |
| --- | ---: | ---: | ---: |
| Previous five appearances | 4.890 | 4.807 | 0.000 |
| **Linear regression** | **4.727** | **4.643** | **−0.163** |
| Random forest | 4.760 | 4.676 | −0.131 |

Mean absolute error (MAE) is the average size of a miss in points. Lower is better. Differences use unrounded scores, so subtracting the displayed numbers can differ by 0.001. Each appearance has equal weight. The overall winner did better than the baseline for 366 of 533 players when each player’s MAE was evaluated separately. Players had different numbers of games.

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

### Offline demo

After installing dependencies, these commands use only invented data. The demo has its own output directory, eight fictional players and a visible synthetic-data warning.

```sh
.venv/bin/python -m pointsahead demo
POINTSAHEAD_RUN=runs/demo .venv/bin/python -m streamlit run app.py --server.port 8502
```

Open [the synthetic demo](http://127.0.0.1:8502). Its scores are useful for testing only. A failed NBA download produces an error and never substitutes demo data.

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
| Test | 2023–24 | 26,095 | 2,774 | 23,321 |

Across the three files, 77,608 rows survived validation, covering 816 distinct players and 3,690 games from October 19, 2021 through April 14, 2024. The source had already dropped non-participants. The first five appearances of every player-season provide history. They cannot be scored. A trade preserves history, while a new season resets it.

Both regressors use last-game points, five-game averages of points and minutes, the population standard deviation of those five scores and the scoring average over all earlier appearances this season. The forest uses 64 trees, a maximum depth of 10, at least 20 samples per leaf and seed 42. Settings were fixed in advance. After validation, both models were refit once on 46,072 eligible rows through April 9, 2023. Their parameters then stayed fixed. Each completed test game could inform the player’s next forecast.

### Reproduce the comparison

The command `.venv/bin/python -m pointsahead nba` rebuilds everything under `runs/nba/`. The same file layout applies to `demo` and `csv`.

| Local file | What to inspect |
| --- | --- |
| `games.sqlite` | Clean appearances and the player-history index |
| `history.parquet` | All test appearances, including warmups, and postgame estimates for the next appearance |
| `predictions.parquet` | Eligible rows with five inputs, actual points, three forecasts and absolute errors |
| `report.json` | Sources, retrieval timestamps, input hashes, rejection counts, splits, settings, versions, MAEs and file hashes |

Run this independent check after the NBA build.

```sh
.venv/bin/python - <<'PY'
from pathlib import Path
import json, math
import pandas as pd
root = Path("runs/nba")
test = json.loads((root / "report.json").read_text())["test"]
rows = pd.read_parquet(root / "predictions.parquet")
assert len(rows) == test["n"] and not rows.duplicated(["player_id", "game_id"]).any()
for name in ("baseline", "linear", "forest"):
    assert rows[name].notna().all()
    mae = (rows["pts"] - rows[name]).abs().mean()
    assert math.isclose(mae, test["mae"][name])
    print(name, round(mae, 6), round(mae - test["mae"]["baseline"], 6))
PY
```

The dashboard rejects missing, stale or inconsistent run files. Rerun the matching build command after changes to the processing code. Run one build at a time per output directory. If publication of the run files is interrupted, rerun the build to restore a consistent snapshot. If a cache digest fails, move the named file aside and rebuild with network access. A fresh installation without saved results reproduced both NBA and demo forecasts exactly. The offline suite covers UI interactions, time ordering, malformed CSVs, input conflicts and failed builds.

## Data and limits

The [pinned dataset card](https://huggingface.co/datasets/cbratkovics/nba-game-logs/blob/903ea37d263855a76cc4ceec93f4439aab79b114/README.md) identifies [Eoin Moore’s box scores](https://www.kaggle.com/datasets/eoinamoore/historical-nba-data-and-player-box-scores) as upstream. The publisher describes personal, non-commercial portfolio use. The CC0 label covers packaging and does not override underlying NBA terms. Only the three raw season files are used. Keep source records and generated data local.

- Each selected season has 1,230 distinct game IDs. The publisher flags seven missing games in 2024–25, outside this comparison. Completeness of every individual box score cannot be guaranteed.
- This is an end-of-day historical replay. It cannot confirm a fixture, predict participation or account for breaking injury news. The last postgame estimate of a season is hypothetical. It never carries into the next season.
- A single held-out season gives limited evidence about future seasons. Player appearances share game conditions and overlapping windows. The observed improvement is small, and no significance claim is made.
- The linear estimator can produce fractional or out-of-range values. Predictions are scored without clipping or rounding. Neither model supplies an uncertainty interval.
- The app serves a saved experiment on the local computer. There is no live feed or hosted service.

**AI assistance** — Codex helped design and implement the pipeline, tests, dashboard and study materials. The reported scores come from running the code on the pinned inputs. The [practice lab](EXERCISES.md) includes an independent extension for checking understanding.
