# gaffer.evaluation

Backtests: predictions for every past gameweek, made as if at the time, to compare
predictors against each other and against what actually happened.

## Running a backtest

```bash
uv run fetch-history                            # once, if data/historical/fpl/ is empty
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
fixture counts come from the live schedule (`schedule.load_live_schedule`): the fixtures
as FPL schedules them now, for each player's current team. Every player in the schedule
is predicted, with a count of 0 for a gameweek without a fixture.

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

## How the runner works

`run_backtest` walks every (season, gameweek t) in order. At t the predictor is given:

- `history`: every per-gameweek row (see `gaffer/history/README.md`) from before t. That's
  this season only, unless `include_earlier_seasons` is set.
- `upcoming`: the players to predict, i.e. everyone with a row at t, with
  `fixtures_next_1/3/5`, their fixture counts over each horizon. Counts only, no results.
  They're counted from the played schedule (`schedule.load_played_schedule`), passed in
  as `run_backtest(..., schedule=...)`.

So a predictor can't see anything from t onwards. A leakage test checks this guarantee.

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

## Known quirks

- **The schedule is as played.** Fixture counts come from the fixtures as finally played.
  At the deadline, a manager might not have known about a postponement or a rearranged
  double yet. That's a small leak about *when* games happened, never about what happened
  in them.
- **Players' fixtures follow the club they played for.** A backtest at GW18 already
  counts a January signing's fixtures for their new club. Like the point above, it's
  about where they played, never what they did there. Rows affected by a transfer may
  need leaving out of test-set evaluation later.
- **Warm-up.** Without earlier seasons, early-season predictions rest on few gameweeks and
  are noisy. Evaluation can leave out the first gameweeks for every predictor alike.

## Predictors

- **`rolling-points`** (`gaffer.predictors.rolling_points`): points per fixture over the
  player's last 5 gameweeks with a fixture (fewer in the warm-up), times their fixtures in
  the horizon. A double gameweek predicts about twice a single, and a blank predicts 0.
