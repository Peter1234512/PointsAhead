# PointsAhead practice lab

Start with exercise 1 on paper. Then use a Python session or a scratch file under `work/` for your experiments. Keep the original source and saved results intact. For each debugging task, predict what will fail, make the smallest possible change, and explain why the fix works.

After following the [setup instructions](README.md), run these commands at the project root. The demo generates fictional games locally. Its scores tell you whether the pipeline works and say nothing about NBA performance.

```sh
.venv/bin/python -m pointsahead demo
.venv/bin/python -m pytest -q
POINTSAHEAD_RUN=runs/demo .venv/bin/python -m streamlit run app.py
```

## 1. Predict before looking at the answer

**Goal** — Recreate the baseline without pandas or the project’s feature code.

Write `prior_five(scores)` for one player in one season. It should return one entry per appearance, with `None` until you have five previous scores. The following fictional sequence contains seven appearances.

```python
scores = [14, 22, 9, 25, 20, 24, 17]
```

1. Write down the inputs available **before** games six and seven.
2. Compute both predictions, both absolute errors and their mean.
3. Change the sixth score from 24 to 44. Predict which outputs change before you rerun the function.
4. Add tests for an empty list and six scoreless appearances.

**Check** — Exactly two of the original forecasts are numbers. Changing a score cannot affect the forecast for that same appearance.

## 2. Decide who played

**Goal** — Separate an observed zero, a missed game and an unknown target.

Build this small input and predict the clean row count and each reason for exclusion. Then run `clean_games` and compare the audit with your answer.

```python
import pandas as pd
from pointsahead.data import clean_games

raw = pd.DataFrame({
    "season": ["2023-24"] * 5,
    "player_id": ["007"] * 5, "player_name": ["Robin Hill"] * 5,
    "team": ["ICE"] * 5, "game_id": ["01", "02", "03", "04", "01"],
    "game_date": ["2023-11-01", "2023-11-03", "2023-11-05",
                  "2023-11-07", "2023-11-01"],
    "minutes": ["10", "0", "15", "12", "10"],
    "pts": ["0", "0", "", "-2", "0"],
})
```

Make a copy of `raw` and change only the last row’s points in the copy to `"4"`. Should the importer pick the last row, average both entries or stop? Explain the consequence for the next five forecasts.

**Check** — Player `007` keeps the leading zeros. Only an appearance with known points can contribute to future history.

## 3. Recover the five inputs with SQL

**Goal** — Audit one forecast from its source rows.

Open the demo dashboard, choose Avery Finch, select the five-game average and inspect the first eligible game. Record the date and forecast. Query the demo database in read-only mode using the player ID `demo-00`, season `2023-24` and the selected game date.

- Return exactly the five preceding dates and point totals. Bind all three values with `?` parameters.
- Compute the baseline by hand. Match it to the dashboard and compare it with the actual score.
- Try the same query using `<=` in place of `<`. Which row entered the window and which row left?

**Check** — Every date in your correct query is earlier than the selected game. Sorting the oldest games first before applying the limit will silently fail later in the season. Repeat with the last eligible game to detect that bug.

## 4. Diagnose a suspiciously good backtest

**Goal** — Catch leakage even when an error score appears plausible.

Run this deliberately broken function on the scores from exercise 1.

```python
import pandas as pd

def broken(scores):
    return pd.Series(scores).rolling(5).mean()
```

Inspect its first numerical forecast and repeat the sixth-score mutation. Fix the function. Next, interleave two players’ rows, shuffle their dates and switch one player to a different team midway through the season. What order and grouping does a correct implementation need?

Use `.venv/bin/python -m pytest -q tests/test_features.py` to see how the production code handles the same challenges.

**Check** — Changing a teammate’s score has no effect. A trade preserves history. A new season requires another five completed appearances.

## 5. Make the comparison fair

**Goal** — Prevent two apparently comparable scores from using different targets.

These two fictional tables deliberately contain the same keys in different orders.

```python
import pandas as pd

actual = pd.DataFrame({"player_id": ["A", "B"], "game_id": ["07", "07"], "pts": [10, 30]})
forecast = pd.DataFrame({"player_id": ["B", "A"], "game_id": ["07", "07"], "pred": [28, 12]})
```

Compare the MAE from subtracting the two columns by position with the MAE after matching both IDs. Then remove one forecast. Write a check that catches the missing key **before** taking a mean. Repeat with a duplicate forecast.

**Check** — The correct computation uses exactly two distinct player-game pairs. Neither a dropped forecast nor a duplicate may silently change the denominator.

## 6. Reconcile one run from three places

**Goal** — Trace the same number through the saved predictions, JSON report and dashboard.

Use `runs/demo/predictions.parquet` and `runs/demo/report.json` to recompute each method’s full-test MAE from actual and predicted points without using the saved error columns. Verify the report’s row count and signed differences from baseline. Pick one player and shorten the date range to a single game. Identify which number should now equal a single absolute error and which numbers should remain constant.

Finally, select an as-of date immediately after the player’s fifth appearance. Compare each next-appearance forecast with the corresponding sixth-game forecast in the replay. Try a date after just four appearances.

**Check** — All three overall MAEs agree with the report before display rounding. Each valid as-of estimate matches the next replay prediction. Four appearances are insufficient.

## 7. Independent extension · Where do forecasts struggle?

**Keep this one for yourself.** Build a breakdown of test error by a player’s **average minutes in the five previous appearances**. The goal is to find out whether the forecasts behave differently for players with smaller or larger recent workloads.

### Acceptance criteria

- Define three groups before inspecting results. Use averages below 15 minutes, from 15 up to but excluding 30, and at least 30.
- Assign each eligible player-game to exactly one group using only information available before tipoff. Changing the target game’s minutes must leave its own group unchanged.
- Show the number of appearances, all three MAEs in points and both differences from baseline in each group. Label empty groups without implying zero error.
- Test both boundaries, an empty group, a player changing teams and the target-game mutation. Confirm the groups cover precisely the original test keys and their count-weighted MAEs reproduce the overall values.
- Keep the existing model settings and evaluation rows fixed. Write two sentences on what the breakdown suggests and why it cannot establish that playing time causes prediction errors.

**Hints** — First identify where the pipeline already knows what was available before a game. Think about how to distinguish an empty group from a group of perfect forecasts. If your overall totals drift, check identity and row counts before looking at rounding.

---

# Solutions for exercises 1–6

Try each task before reading on. Exercise 7 is intentionally open.

### 1. Baseline and mutation

```python
def prior_five(scores):
    return [None if i < 5 else sum(scores[i-5:i]) / 5
            for i in range(len(scores))]

assert prior_five([]) == []
assert prior_five([0] * 6) == [None] * 5 + [0]
assert prior_five([14, 22, 9, 25, 20, 24, 17]) == [None] * 5 + [18, 20]
assert prior_five([14, 22, 9, 25, 20, 44, 17]) == [None] * 5 + [18, 24]
```

Game six sees 14, 22, 9, 25 and 20. The sum is 90, giving 18. Game seven sees 22, 9, 25, 20 and 24. The sum is 100, giving 20. The misses are 6 and 3 points, so MAE is 4.5 points. The mutation adds 20 points to the second window, raising that forecast by 4. The sixth-game forecast remains 18 even though its error changes.

### 2. Cleaning audit

```python
clean, audit = clean_games(raw)
assert clean["player_id"].tolist() == ["007"]
assert clean["pts"].tolist() == [0]
for field in ["dnp_rows", "missing_rows", "invalid_rows", "duplicate_rows"]:
    assert audit[field] == 1
```

Game 01 is a real scoreless appearance and its exact copy counts once. Game 02 has zero minutes. Game 03 has unknown points. Game 04 has an impossible negative score. A second version of game 01 with four points conflicts with the first. Rejecting that conflict prevents a file’s row order from deciding which score influences subsequent windows.

### 3. SQL reconstruction

The first eligible date for Avery Finch in the synthetic test season is November 10, 2023. Replace it with another inspection date to repeat the check.

```python
import sqlite3
from contextlib import closing

query = """
    SELECT game_date, pts FROM games
    WHERE player_id = ? AND season = ? AND game_date < ?
    ORDER BY game_date DESC LIMIT 5
"""
with closing(sqlite3.connect("file:runs/demo/games.sqlite?mode=ro", uri=True)) as db:
    history = db.execute(query, ("demo-00", "2023-24", "2023-11-10")).fetchall()
assert len(history) == 5
print(history[::-1], sum(points for _, points in history) / 5)
```

The synthetic scores are 1, 7, 6, 3 and 3, giving a forecast of 4. The actual score was zero, so the absolute miss was 4 points. The descending order selects the most recent five. Reversing those five makes them easier to compare with a chronological chart. Including November 10 would discard October 21 and leak the target into the prediction.

### 4. The off-by-one bug

```python
import pandas as pd

def fixed(scores):
    return pd.Series(scores, dtype=float).shift(1).rolling(5).mean()
```

The broken function starts on game five. On game six it produces 20 using that game’s own 24. Changing 24 to 44 moves that prediction to 24. The fixed version first gives each row the previous result, then forms the window. For multiple players, sort chronologically inside each player-season and perform both operations within the group. Including team in the grouping would incorrectly reset a traded player’s history.

### 5. Identity before arithmetic

```python
def paired_mae(actual, forecast):
    keys = ["player_id", "game_id"]
    pairs = actual.merge(forecast, on=keys, how="outer", validate="one_to_one",
                         indicator=True)
    if pairs.empty or not pairs["_merge"].eq("both").all() or pairs[["pts", "pred"]].isna().any().any():
        raise ValueError("Every appearance needs one target and one forecast")
    return (pairs["pts"] - pairs["pred"]).abs().mean()

assert paired_mae(actual, forecast) == 2
```

Subtracting by position pairs 10 with 28 and 30 with 12, giving an MAE of 18. Matching the IDs gives misses of 2 and 2. An outer join exposes missing rows on either side. The one-to-one check rejects duplicate keys. The production scorer in `pointsahead/modeling.py` is stricter about order. Because it controls the forecast order itself, it rejects reordered keys immediately.

### 6. Independent metric check

```python
import json
from math import isclose
from pathlib import Path
import pandas as pd

root = Path("runs/demo")
test = json.loads((root / "report.json").read_text())["test"]
rows = pd.read_parquet(root / "predictions.parquet")
assert len(rows) == test["n"]
assert not rows.duplicated(["player_id", "game_id"]).any()
mae = {}
for method in ["baseline", "linear", "forest"]:
    assert rows[["pts", method]].notna().all().all()
    mae[method] = (rows["pts"] - rows[method]).abs().mean()
    assert isclose(mae[method], test["mae"][method], abs_tol=1e-10)
    difference = mae[method] - mae["baseline"]
    assert isclose(difference, test["delta"][method], abs_tol=1e-10)
print("Synthetic demo", mae)
```

The synthetic run has 248 scored appearances. For Avery Finch on November 6, 2023, the fifth completed appearance gives next forecasts of 4.00, 4.25 and 6.62 points for the baseline, linear model and forest respectively, rounded for display. Each matches the November 10 replay.

With one game selected, the player’s filtered MAE is that game’s absolute error. The full-test metrics remain unchanged. The as-of forecast just after game five and the pregame forecast for game six share the same five observations and fixed model. If they disagree, inspect the cutoff date, player ID, season and inclusion of the fifth score before blaming the model.
