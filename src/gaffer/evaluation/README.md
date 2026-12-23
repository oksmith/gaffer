# gaffer.evaluation

Backtests: predictions for every past gameweek, made as if at the time, to compare
predictors against each other and against what actually happened.

## Running a backtest

```bash
uv run fetch-history                            # once, if data/historical/fpl/ is empty
uv run build-understat                          # once; see gaffer/history/README.md for its downloads
uv run fetch-data                               # for the live season, as often as you like
uv run backtest --predictor rolling-points
```

This runs the predictor over every season and writes `data/predictions/{predictor}.parquet`
(gitignored). The predictors are in `gaffer.predictors`. Finished seasons come from
vaastav, and the live season from `fetch-data`'s snapshot in `data/raw/`, so predictions
run up to the latest gameweek FPL has finished checking.

## Predicting the gameweeks to come

```bash
uv run fetch-data                               # a fresh snapshot
uv run predict --predictor rolling-points
```

`predict` (`gaffer/predict.py`) runs the predictor once, for the first gameweek with a
deadline after the snapshot was fetched. The history is every checked gameweek, and the
upcoming fixtures come from the live schedule (`schedule.load_live_schedule`): the fixtures
as FPL schedules them now, for each player's current team. Every player in the schedule
is predicted, with a count of 0 for a gameweek without a fixture.

The model isn't fitted first, so `predict` only works for a predictor with nothing to fit,
such as the baseline.

The output has the predictions table's columns, with `actual` null. Each run is saved to
`data/predictions/upcoming/{predictor}/{fetched_at}.parquet`, named by the snapshot's
fetch time, and never overwritten. Unlike a backtest, these predictions were made before
the games were played, so once they are, the saved runs are a genuinely out-of-sample
record of the predictor. It raises when no gameweek is left to predict.

## Season splits

Every experiment uses the same fixed splits (`evaluation/splits.py`). Results from
different splits can't be compared, so a different split is a different experiment.

| Split    | Seasons            | Used for                                              |
|----------|--------------------|-------------------------------------------------------|
| history  | 2016-17 to 2019-20 | Look-back for features only; never fitted or scored   |
| train    | 2020-21 to 2022-23 | Fitting, and tuning by rolling forward within it      |
| validate | 2023-24            | Choosing a model within an experiment                 |
| test     | 2024-25            | Comparing versions                                    |
| holdout  | 2025-26            | Final reporting, once per model family                |
| live     | 2026-27            | The season being played                               |

`with_split(table)` adds a `split` column, and refuses a season that has none, so a new
season needs a deliberate place in `SEASON_SPLITS`.

**The holdout is sealed in code.** Every evaluation passes its predictions through
`scorable(predictions)` before computing a metric. It raises if any 2025-26 rows are
there. Drop them with `without_holdout(predictions)`, or pass `include_holdout=True` for
a final report. Backtests still predict 2025-26; the guard is on scoring, not predicting.

**The test split is sealed by habit.** Test metrics are computed for every experiment
but are not iterated against. A change to a model after seeing test numbers requires
re-running on holdout for final reporting.

## How a backtest works

A predictor (`gaffer/predictors/predictor.py`) is two things:

- **`build_features(history, upcoming)`**, a function that returns `upcoming` with its features
  added as columns.
  - `upcoming` is the player-gameweeks to predict, with their fixture counts
    (`fixtures_next_1/3/5`) and average difficulty (`difficulty_next_1/3/5`) over each
    horizon. Both come from the played schedule (`schedule.load_played_schedule`).
  - `history` is the per-gameweek table (see `gaffer/history/README.md`) without its targets:
    an earlier gameweek's `points_next_5` would give away points from the one being predicted.
- **A model**: any class with `fit(rows)` and `predict(rows)`. `fit` gets the features with
  their targets (`points_next_1/3/5`), and `predict` gets the features alone. It returns
  season, gameweek, `code`, horizon and prediction, for every row and horizon.

`run_backtest` builds the features for every gameweek at once, fits the model once on the
train seasons, and predicts every season with it. Add a predictor to `PREDICTORS` in
`backtest.py` to run it.

**The same function builds features for a backtest and for `predict`,** which passes just the
gameweek to come. So the two can't drift apart.

**Features must use only gameweeks before their own.** `history` holds later ones too, so
every backtest checks this before it fits anything. At GW2, GW19 and GW38 of each season, it
builds the features again from only the earlier rows, and raises if they differ.
`check_no_leakage` can check any other gameweeks.

## The predictions table

**One row per player per gameweek per horizon.** Keyed on (`season`, `gameweek`, `code`,
`horizon`, `predictor`).

| season  | gameweek | code   | horizon | prediction | actual | predictor      |
|---------|----------|--------|---------|------------|--------|----------------|
| 2024-25 | 24       | 118748 | 1       | 14.4       | 29     | rolling-points |
| 2024-25 | 24       | 118748 | 3       | 36.0       | 63     | rolling-points |
| 2024-25 | 24       | 118748 | 5       | 50.4       | 84     | rolling-points |

- `horizon` is 1, 3 or 5 gameweeks, starting at t.
- `actual` is the points scored over the horizon (`points_next_n`). It's null when the
  horizon runs past the season's last gameweek. Those rows can't be scored.
- `prediction` is null when the predictor has nothing to go on, e.g. a player's first
  gameweek of the season for the rolling-points baseline.

## Scoring predictions

```bash
uv run score rolling-points rolling-points-3    # any saved predictions in data/predictions/
```

This prints three tables, each for every horizon (5 gameweeks first):

- **By split:** train, validate and test. History seasons aren't scored, the holdout is sealed,
  and the live season is still being played. A trained model's train scores flatter it, so
  they're only for spotting overfitting.
- **By season**, for the same seasons.
- **By position**, for validate (2023-24) only, as that's the season models are chosen on.

Each row gives the scores for **all players**, and for **recent players**: those with minutes in
any of the 5 gameweeks before, that season. They're the ones a manager picks from, so judge
whether a model is better on them. A baseline ranks everyone far better (0.77 against 0.49), mostly
by spotting who won't play.

- **`rmse`**, **`mae`** and **`mean_error`** are of prediction minus actual. A negative
  `mean_error` means predictions are too low.
- **`spearman`** is the rank correlation of predictions with actual points within each gameweek,
  then averaged over gameweeks.
- **Read MAE alongside `mean_error`.** MAE rewards predicting low: cutting every rolling-points
  prediction by 25% improved its MAE from 3.77 to 3.47 (2023-24, 5 gameweeks), with the players
  ranked the same.

When several predictors are scored together, only rows every one of them predicted are scored,
so they're compared on the same players. The command says how many rows that leaves out.

In a notebook, `scoring.comparable(predictions)` keeps those rows, and
`scoring.score(predictions, gameweeks, by=[...])` scores them by any columns of the
predictions, plus `split` and `position`. `score` refuses holdout rows (see `splits.scorable`).

## Known quirks

- **The schedule is as played.** Fixture counts come from the fixtures as finally played.
  At the deadline, a manager might not have known about a postponement or a rearranged
  double yet. That's a small leak about *when* games happened, never about what happened
  in them.
- **Players' fixtures follow the club they played for.** A backtest at GW18 already
  counts a January signing's fixtures for their new club. Like the point above, it's
  about where they played, never what they did there. Rows affected by a transfer may
  need leaving out of test-set evaluation later.
- **Train predictions flatter a model.** Every season is predicted, including the ones it was
  fitted on. `with_split(predictions)` tells them apart.
- **Warm-up.** The baseline uses only the current season, so its early-season predictions rest
  on few gameweeks and are noisy. Evaluation can leave out the first gameweeks for every predictor alike.

## Predictors

- **`rolling-points`** (`gaffer.predictors.rolling_points`): points per fixture over the
  player's last 5 gameweeks with a fixture (fewer in the warm-up), times their fixtures in
  the horizon. A double gameweek predicts about twice a single, and a blank predicts 0.
- **`rolling-points-3`**: the same over the last 3 gameweeks. For another window, add
  `rolling_points.build_features(n)` to `PREDICTORS`.
