# PointsAhead learning guide

Start with one prediction. Imagine closing the box score on April 11 and writing down what you expect Stephen Curry to score the next time he plays. You can use every completed appearance through that evening. If your calculation needs his minutes on April 12, you have already looked ahead.

The project repeats that thought experiment for 23,321 held-out appearances. The skill to practice is explaining exactly what was known at each step.

## Before you start

You should be able to write a Python function, slice a list, read a table, and use SQL `SELECT`, `WHERE` and `ORDER BY`. The math starts with averages, absolute values and a weighted sum. For a refresher, do [exercise 1](EXERCISES.md) on paper before opening the code.

Run the [setup commands](README.md#run-locally). For a small offline experiment, run `.venv/bin/python -m pointsahead demo`. Keep a terminal open so you can inspect one function and run its tests immediately.

## Follow one row through the project

```text
Chosen source ──> load_source ──> clean_games ──> write_games
                                                      │
                                     SQLite <──> read_games
                                                      │
                                                 split_seasons
                                        ┌─────────────┴─────────────┐
                                 features before game        features through game
                                        │                           │
                             train, validate, refit          fixed final models
                                        │                           │
                              forecast and score             next_appearances
                                        │                           │
                             predictions.parquet              history.parquet
                                        └─────────────┬─────────────┘
                                           report.json + load_run
                                                      │
                                             Streamlit dashboard
```

The left path answers “What would I have predicted for this game?” The right path answers “What would I predict after seeing this game?” For two successive appearances, yesterday’s estimate for the next game and today’s pregame estimate must agree.

## Milestone 1 · From messy rows to a baseline

### Start with identity

A row represents one player in one game. A game has many players and a player has many games, so neither ID is unique by itself. SQLite uses the pair `(player_id, game_id)` as its primary key. Text IDs preserve leading zeros. A separate unique constraint on player and date catches two games with no trustworthy same-day order. A history index on `(player_id, season, game_date)` supports fetching one player’s recent games in order.

A duplicate could otherwise count the same performance twice. Identical rows collapse after normalization. Conflicting versions stop the import for review. A missing score stays unknown. Zero points in ten minutes is a valid observation. Zero minutes and no score describes a non-appearance.

The import replaces the table in a transaction. If an insert fails, SQLite rolls the transaction back. At the run level, the pipeline writes and verifies the files in a temporary directory before moving them into place. A reader checks the file hashes so a partially replaced run cannot silently mix results.

### Calculate the baseline by hand

These scores are fictional. Before game six the five available scores are 14, 22, 9, 25 and 20. Their sum is 90.

| Game | Available window | Forecast | Actual | Absolute error |
| --- | --- | ---: | ---: | ---: |
| 6 | 14, 22, 9, 25, 20 | 18 | 24 | 6 |
| 7 | 22, 9, 25, 20, 24 | 20 | 17 | 3 |

The mean absolute error is (6 + 3) ÷ 2 = **4.5 points**. One miss was too low and the other too high. The absolute values keep them from cancelling. If the sixth score changes from 24 to 44, its own forecast stays 18 and the seventh rises to 24.

For one already sorted player-season, the essential pandas expression is `scores.shift(1).rolling(5).mean()`. The shift puts the last completed score on the current row. The rolling window then contains only earlier results. A window without the shift would include the answer. That is **data leakage**. In the full code, both operations happen inside each player-season. Grouping by team as well would erase valid history after a trade.

Sorting is the major ordering step and takes about O(n log n) work for n rows. A running sum for a five-game window needs only the incoming and outgoing values. In a streaming version you could keep a five-item queue plus season totals for each active player. Here a pandas table makes the whole historical replay easy to inspect.

**What was checked** — 22 ingestion tests and four feature tests cover malformed rows, duplicate conflicts, rollback, cache checks, season resets, trades, hand calculations and changed outcomes. Importing twice preserved all 77,608 clean rows. An upstream omission remains invisible if the corresponding record never arrived.

**Explain without looking**

1. Why would using only game ID as a primary key discard valid data?
2. Which five observations feed game six, and what changes after a trade?
3. Why does a zero-point appearance belong in a window while a DNP does not?

## Milestone 2 · From a baseline to a fair comparison

### Understand the five inputs

| Feature | Meaning before the current game | Why it might help |
| --- | --- | --- |
| `last_pts` | Previous appearance’s score | Captures a very recent change, though a single game is noisy |
| `avg_pts_5` | Mean of the previous five scores | The entire baseline and a short-term estimate of form |
| `avg_minutes_5` | Mean of minutes in those five games | A rough measure of scoring opportunities |
| `std_pts_5` | Population standard deviation of the five scores | Describes how spread out those scores were |
| `season_avg_pts` | Average of every earlier appearance in this season | Provides a longer history that changes more slowly |

For the standard deviation, subtract the five-game mean from each score, square the differences, average them and take the square root. We divide by five because we are describing the five observed values. The model has no direct access to the target game’s minutes, the season’s eventual average, player IDs, or player names.

### Two ways to learn

**Linear regression** fits an intercept and one weight per feature by minimizing the sum of squared training errors. It adds the weighted inputs. A coefficient describes a fitted relationship with the other inputs held fixed. Several inputs summarize the same games, so changing one independently may be unrealistic. Treat coefficients as clues about this model, never causal effects.

Here is an approximate reconstruction of the fitted model’s April 12 forecast for Curry. The coefficients were read from a fresh fit on the two earlier seasons. Values below are rounded for hand calculation.

```text
  0.456065                         intercept
+ 0.071926 × 22                    previous points
+ 0.235411 × 23                    five-game scoring mean
+ 0.040219 × 32.8                  five-game minutes mean
− 0.025228 × 5.6921                five-game scoring spread
+ 0.611948 × 26.342466             earlier season average
≈ 24.75 points
```

The actual result was 33 points. The model missed by 8.25. Compare that with the baseline’s 10-point miss. One example shows how the estimate works. The full test set tells you how well it usually works.

**Random forest regression** trains many decision trees on samples of training rows drawn with replacement. A tree can split first on historical minutes, then on recent scoring within each branch. A leaf averages its training targets. The forest averages the trees’ predictions. The 64 trees are limited to depth 10 and at least 20 samples per leaf. These controls reduce the chance that a tree memorizes tiny, unusual groups. The tradeoff is less flexibility for rare cases.

That tendency to memorize is **overfitting**. A telltale sign would be a large advantage in training that disappears on later games. The forest finishing behind linear regression here does not by itself prove overfitting.

### Protect the test season

1. Fit on 2021–22 and evaluate on 2022–23. Both models use predefined settings. No scaler or imputer learns values from future rows.
2. Refit once on the first two seasons. Freeze the resulting models before using 2023–24 outcomes. A random split could train on games that took place after the games being predicted.
3. Update each player’s history as games finish. The input values change while the fitted weights and tree splits stay fixed. Requiring five prior appearances excludes 2,774 test rows, including every appearance for 37 players with at most five games.
4. Require matching player-game keys and finite forecasts. Compute the average absolute miss for each method on those exact rows. The signed comparison is model MAE minus baseline MAE. Negative means the average miss shrank.

Linear regression averaged 4.643444 points of error against 4.806766 for the baseline. The relative reduction is approximately 100 × (4.806766 − 4.643444) ÷ 4.806766 = **3.4%**. For Curry alone, the forest averaged 7.27 points of error and linear regression averaged 7.45. A model can win across the league and lose for one player.

**What was checked** — Four modeling tests cover split boundaries, misaligned keys, missing forecasts, MAE arithmetic, future mutations and consistency between the two forecast clocks. The clean build reproduced 23,321 held-out predictions per method. Results cover one season, with repeated observations of the same players. They establish neither significance nor future performance.

**Explain without looking**

1. What changes after a test game, and what must stay fixed?
2. How can two methods both return 100 forecasts while scoring different players?
3. Why might a simpler linear model be competitive with a forest in this experiment?

## Milestone 3 · From a saved run to an inspectable dashboard

The top cards summarize every eligible appearance. The player chart recomputes the selected method’s MAE over just the chosen player and dates. If the date range contains one scored game, the filtered MAE equals that single miss. A blank selection is never interpreted as a perfect score.

The replay uses history before a game even if those earlier games fall outside the chart range. The as-of view uses the most recent completed appearance through a selected day in the test season. It can make a conditional estimate without knowing when the next game will happen. There is no schedule or injury feed. At season end, another appearance is purely hypothetical.

**What was checked** — Five Streamlit tests exercise player and method changes, game inspection, an empty range, insufficient history, missing or corrupt files and the result headline. Two pipeline tests cover CSV import, failed replacement, deterministic reruns and invalid reports. Desktop and phone-width browser checks covered replay, next appearance and error sorting controls. The narrow table scrolls horizontally for additional columns.

**Explain without looking**

1. Why must a chart starting on April 12 still look up earlier games?
2. How could stale cached files make a valid prediction look wrong?
3. Which number should change when the user selects one player, and which numbers should stay fixed?

## Milestone 4 · From a provider refresh to a public explorer

The hosted app cannot download data or train a model while a visitor waits. A refresh happens in the terminal instead. `python -m pointsahead refresh` resolves the provider’s current commit once and checks the file’s size and SHA-256 against the provider’s metadata. It then compares coverage with the previous accepted snapshot and rebuilds forecasts with the fitted settings unchanged. An accepted revision lands in its own archive folder, and a failed check leaves the previous snapshot untouched.

`python -m pointsahead.public_season` turns one accepted archive into the compressed file the app reads. It joins the verified provider box scores to the saved history on player and game IDs and refuses to publish if any appearance is unmatched. It also stops when points or minutes disagree with the saved run, or when a box score breaks basketball arithmetic. Points must equal 2 × FGM + 3PM + FTM, rebounds must equal offensive plus defensive, and makes cannot exceed attempts. Playing time is stored as whole seconds, so no rounding creeps into the minutes averages.

`pointsahead/explorer.py` computes every table from those rows. Averages divide season totals by games played. Shooting percentages divide total makes by total attempts instead of averaging each game’s percentage. A 1-for-1 night should not count as much as a 10-for-20 night. True shooting, `PTS ÷ (2 × (FGA + 0.44 × FTA))`, credits threes and free throws in one number.

**What was checked** — An end-to-end test publishes invented box scores through a refresh and confirms every exported stat matches its source row. Further tests show that inconsistent or stat-free provider files are rejected. Unit tests pin the percentage and true-shooting arithmetic, split labels, minute formatting and tie order in the leaderboards. App tests reconcile the player splits, league totals and game logs with the published file and drive every filter. A browser check confirmed that selecting a table row opens that player’s page.

**Explain without looking**

1. Why does the export compare points and minutes with the saved run before publishing any other stat?
2. A player shoots 1-for-1 one night and 5-for-20 the next. What field-goal percentage do the two methods give?
3. What happens to the hosted app if the provider publishes an older revision tomorrow?

## Read the code in this order

| File | What to follow |
| --- | --- |
| [README.md](README.md) | Reproduce one forecast and check the scoreboard |
| [pointsahead/__main__.py](pointsahead/__main__.py) | Command-line arguments, source selection and error handling |
| [pointsahead/pipeline.py](pointsahead/pipeline.py) | Follow `build` from the first read to the final file replacement |
| [pointsahead/sources.py](pointsahead/sources.py) | Compare verified downloads, CSV import and synthetic generation |
| [pointsahead/data.py](pointsahead/data.py) | Trace the cleaning masks, database constraints and transaction |
| [pointsahead/features.py](pointsahead/features.py) | Trace one group twice, with and without the one-row shift |
| [pointsahead/modeling.py](pointsahead/modeling.py) | Follow the chronological split, two fits, keyed predictions and scores |
| [pointsahead/artifacts.py](pointsahead/artifacts.py) | See how a report is matched to its files and how the two clocks are checked |
| [pointsahead/provider.py](pointsahead/provider.py) and [pointsahead/refresh.py](pointsahead/refresh.py) | Follow one refresh from the provider commit to an accepted archive |
| [pointsahead/public_season.py](pointsahead/public_season.py) | See which checks a box score must pass before it is published |
| [pointsahead/explorer.py](pointsahead/explorer.py) | Trace averages, shooting percentages, splits and leaderboards |
| [app.py](app.py) and [pointsahead/ui.py](pointsahead/ui.py) | Follow widget selections to the filtered chart, metric cards, player pages and league table |
| [tests/](tests/) | Read the test files as executable examples of the contracts above |
| [requirements.txt](requirements.txt) and [.streamlit/config.toml](.streamlit/config.toml) | Check dependency versions, the local server address and theme |

## One week of independent practice

| Day | Work for 30–60 minutes | Evidence you understood it |
| --- | --- | --- |
| 1 | Recreate the baseline on paper and in plain Python. | Explain the sixth-score mutation without running code. |
| 2 | Work through the cleaning examples and query five earlier rows with SQL. | Match a dashboard forecast by hand. |
| 3 | In a scratch copy, remove the shift and run the feature tests. Restore the correct version. | Predict a specific failure before seeing its output. |
| 4 | Trace the inputs and fitted weights of one linear forecast. Sketch a two-level decision tree. | Explain why the two methods can disagree. |
| 5 | Recompute MAE from the saved forecasts. Compare one player with the overall winner. | Explain the denominator and how the sign of the difference works. |
| 6 | Start the unsolved prior-minutes extension in [exercise 7](EXERCISES.md). | Write boundary tests before implementing the groups. |
| 7 | Finish your extension, then rehearse five [interview questions](INTERVIEW_PREP.md) without notes. | Explain one design tradeoff, one failure you fixed and a limit of the result. |

The application runs now. Independent practice is still yours. Before claiming personal ownership of a change in an interview, be ready to reproduce it and explain how you tested it.
