# PointsAhead

**Can a model predict an NBA player’s next scoring total more accurately than the average of their last five games?**

PointsAhead is a basketball analytics project that will replay past games one at a time. Before each appearance, it will estimate the player’s points from earlier box scores. Once the final score is known, it will show how far each prediction missed.

**Status** · Project outline only. Implementation and evaluation are pending.

## One prediction, step by step

Suppose a player scored **14, 22, 9, 25 and 20** points in their last five appearances. The simplest forecast for game six is **18 points**.

| Before tipoff | After the game | Looking ahead |
| --- | --- | --- |
| The five-game average predicts 18. | If the player scores 24, the forecast misses by 6. | The 24 replaces the oldest score, 14. The next forecast rises to 20. |

This example uses fictional scores. The sixth game can change the seventh prediction, but it can never change its own.

## The experiment

Three methods will predict the same set of player appearances.

| Method | Question |
| --- | --- |
| Five-game average | How far can we get with recent scoring alone? |
| Linear regression | Do longer scoring trends and prior minutes improve the estimate? |
| Random forest | Does the relationship between playing time and scoring change at different workload levels? |

Training games will come before evaluation games. The comparison will use **mean absolute error (MAE)**, the average number of points each forecast misses by. Lower is better. The results will include the number of predictions, dates covered and each model’s difference from the five-game average.

## The dashboard

Pick a player, trace their scoring over time and inspect a single forecast alongside the five games behind it. Compare predicted and actual points, find the largest misses and see whether the same method performs best across players.

The forecast assumes the player takes the court. It does not predict availability or treat a missed game as zero points.

## Planned stack

Python and pandas for game logs and rolling statistics · SQLite for local storage · scikit-learn for regression and evaluation · Streamlit for the dashboard · pytest for automated checks
