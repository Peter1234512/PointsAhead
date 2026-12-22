# PointsAhead interview practice

Pick one question from each section. Give yourself 45 seconds per answer, then try the follow-up without looking at the code. Bring a saved report and one player-game example to the discussion. If you only ran the synthetic demo, use it to explain mechanics and leave NBA performance claims out.

## Framing the experiment

### 1. What does PointsAhead predict?

It estimates the points a player will score in their next regular-season appearance, conditional on playing. It compares a five-game average, linear regression and a random forest on the same later appearances. The narrow target makes evaluation clear but leaves playing status unknown.

**Follow-up** — What additional data would you need to forecast points per scheduled game, including absences?

### 2. Why use a five-game average as the benchmark?

A fan can reproduce it from five box scores. It responds quickly to a change in role, but one unusually high score stays in the average for five forecasts. A model needs to improve on this useful, low-cost alternative to justify its added complexity.

**Follow-up** — How would you select a different window without making the final test optimistic?

### 3. How does one forecast work by hand?

For fictional scores of 14, 22, 9, 25 and 20, the total is 90. Dividing by five gives 18. An actual score of 24 produces a six-point miss. The following baseline rises to 20 as 24 replaces 14. Each game receives equal weight, even if one came in unusually short minutes.

**Follow-up** — If the sixth score changes to 44, which predictions and errors can change?

### 4. Which players does the experiment represent poorly?

In the NBA test season, 533 of 570 players had an eligible forecast. A player with six games supplies one eligible target, while an 82-game player can supply 77. This makes the comparison consistent across methods but gives regular starters and rotation players more influence on the overall score.

**Follow-up** — How would you report a second metric that gives every evaluated player equal weight?

## Source data and storage

### 5. How would you reproduce the exact dataset?

The NBA loader in `pointsahead/sources.py` requests three season files at a pinned revision and checks their SHA-256 digests, even on cache hits. The run records provenance and coverage. Pinning prevents silent changes but leaves later source corrections outside the experiment. The provider describes personal, non-commercial portfolio use and flags separate terms for the underlying data.

**Follow-up** — What can a matching checksum tell you, and what can it never establish about missing games?

### 6. Why keep a zero-point game but exclude a DNP?

A player who took the court and scored zero provides a valid scoring outcome. The NBA source already omits DNPs, and the local CSV importer checks them explicitly. Including a missed game as zero would mix availability with scoring ability. Conditioning on playing answers a simpler question but can hide changes in availability. A missing target for someone who played is a separate data-quality issue.

**Follow-up** — What should happen when a row shows zero minutes and eight points?

### 7. Why reject conflicting duplicates and ambiguous player dates?

An exact duplicate adds no information. Two different scores for one player-game could alter several later predictions. Two appearances on one date need reliable ordering. Stopping the import costs convenience but prevents the input file’s row order from becoming a hidden modeling assumption.

**Follow-up** — If the league provided reliable tipoff and completion timestamps, how would you change the ordering rule?

### 8. Why is the SQLite key a pair of IDs?

A game includes many players, and a player appears in many games. The pair `(player_id, game_id)` identifies one appearance. Text IDs preserve leading zeros and survive name changes. The composite key takes more space than a single integer, but it directly enforces the unit being modeled.

**Follow-up** — What would break if you joined forecasts to actuals on game ID alone?

### 9. What does the player-history index speed up?

The index begins with `player_id` and `season`, followed by `game_date`. SQLite can find one player-season and walk backward from a date to fetch recent games. The index uses storage and adds work on each write. Its value depends on the query and workload.

**Follow-up** — How would you use `EXPLAIN QUERY PLAN` to check the query in [exercise 3](EXERCISES.md#3-recover-the-five-inputs-with-sql)?

### 10. What makes an import safe to repeat?

The SQLite writer replaces the complete snapshot in a transaction. Replaying the same clean input yields the same rows. If insertion fails, the transaction can roll back the deletion. This simple approach fits small season files but rewrites rows that an incremental process could leave untouched.

**Follow-up** — How would you test that an intentionally failed write preserved the previous snapshot?

## Features and time

### 11. Which values can the models see before tipoff?

The five inputs are the last score, mean points and minutes across the prior five games, population standard deviation of those five scores and the season scoring average through the previous appearance. The short windows react to recent form, while the longer average is steadier. None captures a newly announced role change.

**Follow-up** — Why is using the target game’s realized minutes especially tempting and dangerous?

### 12. Where could a one-row error leak the answer?

In `pointsahead/features.py`, historical points and minutes shift one row within each player-season before the rolling window runs. Without that shift, one fifth of the target’s points enters its own average. The corrected version leaves early predictions unavailable and requires separate handling of those rows.

**Follow-up** — How would you detect this bug with a single changed score even if the reported MAE looked reasonable?

### 13. Why group by player and season, leaving team out?

The player’s recent scoring history follows them through a trade. Resetting at a season boundary limits the effect of long breaks and roster changes. The choice sacrifices early-season coverage and can be slow to reflect a new role immediately after a trade.

**Follow-up** — How would you evaluate a trade indicator if only pregame roster data were available?

### 14. Why include scoring variability as well as average points?

Five identical scores of 18 and the sequence 14, 22, 9, 25, 20 both average 18. Their consistency differs. Using `ddof=0` summarizes the five observed games as a complete window. Five observations give a noisy description of a player’s longer-term variability.

**Follow-up** — Can a single standard deviation input turn a point estimate into a calibrated prediction interval?

### 15. Which data structure would support a live version of the baseline?

The batch pipeline sorts rows and applies grouped pandas windows. For a stream arriving in order, a dictionary keyed by player-season could hold a five-item deque and running sum. Removing the oldest item and adding the latest gives constant-time updates per appearance. Correcting an old score becomes more complicated because later forecasts may need replaying.

**Follow-up** — Which additional state would you retain for the season average?

### 16. Why use the same chronological boundary for all players?

The NBA experiment trains on 2021–22, validates on 2022–23 and tests on 2023–24. The split checks season boundaries before removing warmup rows. Splitting each player independently could put one player’s late-season result into training while evaluating another player earlier in that season. Global cutoffs reflect deployment timing but leave only one season for final evaluation.

**Follow-up** — How could successive historical validation seasons reveal instability across years?

## Models and evaluation

### 17. What does linear regression learn?

It learns an intercept and one weight per input by minimizing squared residuals. This makes the calculation inspectable, although correlated features such as recent and season averages can make individual weights unstable. A weight describes an association conditional on the other inputs. It cannot establish that changing minutes causes a specific scoring increase.

**Follow-up** — Why can ordinary linear regression produce a negative points forecast?

### 18. How can a random forest use these inputs differently?

Each tree splits training examples into groups using feature thresholds and predicts the mean outcome in a leaf. The forest averages those predictions across trees trained on resampled rows. It can represent interactions, such as recent scoring mattering differently at higher workloads, but the full prediction takes more effort to explain than a weighted sum.

**Follow-up** — Why might a forest struggle to extrapolate to a scoring level absent from training?

### 19. How did you limit overfitting?

The forest uses 64 trees with maximum depth 10, at least 20 training observations per leaf and seed 42. Depth and leaf size limit how narrowly a tree can specialize. A larger minimum leaf can smooth noise while missing a real pattern in a small subgroup. The seed aids repeatability without guaranteeing accuracy.

**Follow-up** — Which partition should you use if you want to compare alternative leaf sizes?

### 20. Where does preprocessing belong?

The five historical inputs are numerical and complete on eligible rows. The two estimators can fit them directly. If I introduced a learned imputer, scaler or encoder, I would fit it inside the training data for each evaluation stage and reuse it for later rows. Dropping warmup rows simplifies the experiment but excludes new players.

**Follow-up** — How could a full-season imputation value leak information even if all targets were hidden?

### 21. Can test-season outcomes ever enter a later prediction?

Yes. A result becomes available for future history once that game has finished. After validation, the pipeline refits on the two earlier seasons and holds the model parameters fixed during the test replay. Updating features this way simulates one-step forecasting. It cannot measure how well a single preseason forecast would predict every game.

**Follow-up** — How would a forecast made four games ahead change which values are available?

### 22. Why report MAE if the estimators use squared-error objectives?

MAE is the mean of absolute misses in points. A 10-point miss counts twice as much as a five-point miss. Squared loss counts it four times as much. The fitting objectives target conditional means, while the best absolute-loss point estimate is a conditional median. Reporting MAE gives a readable comparison but need not favor the fitted objectives.

**Follow-up** — What secondary metric would you add if a few very large misses mattered disproportionately?

### 23. What makes the three scores comparable?

Use exactly one unrounded forecast from each method for every eligible player-game. Check distinct keys, missing values and alignment before scoring. Otherwise an estimator could appear to win by dropping difficult games. Refusing to score a partial result is stricter than comparing only the overlap, but makes coverage failures visible.

**Follow-up** — Can equal row counts still conceal a mismatch? Give a two-row counterexample.

### 24. How would you defend the winning method?

On 23,321 scored appearances from November 2, 2023 through April 14, 2024, linear regression had the lowest MAE at 4.643 points. The forest scored 4.676 and the five-game average scored 4.807. Using unrounded values, the linear model reduced the average miss by 0.163 points, about 3.4%. I would favor it here for its small gain and simple calculation, while acknowledging the remaining error of more than four points per appearance on average.

**Follow-up** — Why can a model improve overall MAE while losing for a particular player?

### 25. How sure are you that a small improvement would repeat?

A single held-out season supplies a historical comparison. Errors share players, games and overlapping windows, so treating every row as independent can overstate precision. A follow-up study could compare paired error differences across later seasons and examine uncertainty using time blocks. More historical checks take time and still cannot guarantee the next season.

**Follow-up** — Why should both methods use the same sampled blocks when estimating the uncertainty of their difference?

## Testing and product decisions

### 26. What test would you show first in a code review?

I would change the sixth fictional score from 24 to 44 and confirm its own pregame features stay fixed. The seventh baseline should rise from 20 to 24. Checking both invariance and the expected later change catches leakage and a frozen history. One example still needs support from shuffled, multi-player and season-boundary tests.

**Follow-up** — Why must you hold the fitted model fixed when checking whether future rows alter old forecasts?

### 27. How does the dashboard explain a prediction without retraining?

It reads the saved run, shows five preceding dates and scores, and compares the selected forecast with the actual result. Full-test and filtered metrics answer different questions. The loader checks file digests and the processing code fingerprint. Saved artifacts keep filters responsive but require a rebuild when data or model settings change. The five scores explain the arithmetic baseline directly. The learned models also use other inputs.

**Follow-up** — How would you test a date filter that contains no appearances?

### 28. Why can an as-of forecast disagree with what a fan expects today?

An as-of forecast uses completed games through a selected historical date and a model trained on earlier seasons. It assumes another appearance in the same season. It knows neither future availability nor a confirmed fixture. This makes the estimate reproducible but limits its usefulness for live roster decisions.

**Follow-up** — Which dates, data mode and sample sizes would you show before someone interprets a dashboard number?

### 29. How do you keep a public app current without retraining in front of users?

A terminal command checks the provider for a new commit, verifies the file’s checksum and compares coverage with the last accepted snapshot. It rebuilds forecasts with the fitted settings unchanged and publishes a compressed file the app reads. Merging that file into `main` redeploys the app. Visitors only read saved numbers, so the page stays fast and every figure traces back to one provider revision. The cost is a manual step whenever new games arrive.

**Follow-up** — What would you change to run the refresh on a schedule, and which failures should page someone?

### 30. How do you know the published box scores match the forecasts?

The export joins the provider’s box scores to the saved history on player and game IDs and stops if any appearance fails to match. It also stops if points or minutes differ from the values the models used. Each line must pass basketball arithmetic: points equal 2 × FGM + 3PM + FTM, rebounds equal offensive plus defensive, and makes never exceed attempts. App tests then confirm that league totals, player splits and game logs add up to the published file.

**Follow-up** — Which of those checks would catch a provider that swapped two players’ rows in one game?

### 31. Why compute shooting percentage from totals instead of averaging each game?

Averaging per-game percentages gives a 1-for-1 night the same weight as a 10-for-20 night. Dividing total makes by total attempts weights each shot equally. That matches how the league reports the stat and keeps low-volume games from distorting it. Games with no attempts simply drop out instead of producing a division by zero.

**Follow-up** — When could a per-game average be the more useful summary?
