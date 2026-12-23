"""Scores predictions against the points actually scored, for all players and for those playing lately."""

import argparse
import logging
from collections.abc import Sequence

import polars as pl

from gaffer.config import PREDICTIONS_DIR, RAW_DIR
from gaffer.evaluation.splits import TEST, TRAIN, VALIDATE, scorable, with_split
from gaffer.history.gameweeks import load_player_gameweeks

logger = logging.getLogger(__name__)

# A player counts as recent at gameweek t with minutes in any of this many gameweeks before it,
# that season. These are the players a manager would actually pick from.
RECENT_GAMEWEEKS = 5
_KEYS = ["season", "gameweek", "code"]
_ROW_KEYS = [*_KEYS, "horizon"]
# The splits `score` the command reports. History seasons are never scored, the holdout is sealed,
# and the live season is still being played.
_REPORTED_SPLITS = (TRAIN, VALIDATE, TEST)


def comparable(predictions: pl.DataFrame) -> pl.DataFrame:
    """`predictions` at only the rows every predictor in it predicted, so they're scored on the same players."""
    predictors = predictions.get_column("predictor").n_unique()
    every_predictor = (
        predictions.filter(pl.col("prediction").is_not_null())
        .group_by(_ROW_KEYS)
        .agg(pl.col("predictor").n_unique().alias("predictors"))
        .filter(pl.col("predictors") == predictors)
    )
    return predictions.join(every_predictor.select(_ROW_KEYS), on=_ROW_KEYS, how="semi")


def score(predictions: pl.DataFrame, gameweeks: pl.DataFrame, *, by: Sequence[str]) -> pl.DataFrame:
    """Scores for each group of `by`, for all players and for recent ones (`players` is "all" or "recent").

    - `rmse`, `mae` and `mean_error` are of prediction minus actual, so a negative `mean_error`
      means predictions are too low.
    - `spearman` is the rank correlation of predictions with actuals within each gameweek,
      averaged over the gameweeks. A gameweek where either can't be ranked is left out.

    `by` can name any column of `predictions`, `split` or `position`. Rows without an actual
    (their window runs past the season's end) aren't scored. `gameweeks` is the per-gameweek
    table, for positions and minutes.

    Raises
    ------
    ValueError
        If `predictions` has holdout rows, a missing prediction, or a row `gameweeks` doesn't have.
    """
    rows = scorable(predictions).filter(pl.col("actual").is_not_null())
    unpredicted = rows.filter(pl.col("prediction").is_null()).height
    if unpredicted:
        raise ValueError(f"{unpredicted} rows have no prediction; compare predictors with comparable()")

    recent_minutes = pl.col("minutes").shift(1).rolling_sum(RECENT_GAMEWEEKS, min_samples=1)
    players = gameweeks.sort("gameweek").select(
        *_KEYS,
        "position",
        (recent_minutes.over("season", "code").fill_null(0) > 0).alias("recent"),
    )
    joined = with_split(rows).join(players, on=_KEYS, how="left")
    unknown = joined.filter(pl.col("position").is_null()).select(_KEYS).unique().sort(_KEYS)
    if not unknown.is_empty():
        raise ValueError(f"no per-gameweek row for {unknown.height} predictions, such as {unknown.row(0)}")

    return pl.concat(
        [
            _scores(joined, by).with_columns(pl.lit("all").alias("players")),
            _scores(joined.filter("recent"), by).with_columns(pl.lit("recent").alias("players")),
        ]
    ).select(*by, "players", "rows", "rmse", "mae", "mean_error", "spearman")


def _scores(rows: pl.DataFrame, by: Sequence[str]) -> pl.DataFrame:
    error = pl.col("prediction") - pl.col("actual")
    errors = rows.group_by(by).agg(
        pl.len().alias("rows"),
        (error**2).mean().sqrt().alias("rmse"),
        error.abs().mean().alias("mae"),
        error.mean().alias("mean_error"),
    )
    each_gameweek = [*by, *(key for key in ("season", "gameweek") if key not in by)]
    ranks = (
        rows.group_by(each_gameweek)
        .agg(pl.corr("prediction", "actual", method="spearman").alias("spearman"))
        .with_columns(pl.col("spearman").fill_nan(None))
        .group_by(by)
        .agg(pl.col("spearman").mean())
    )
    return errors.join(ranks, on=by, how="left", nulls_equal=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score saved backtest predictions on the train, validate and test seasons."
    )
    parser.add_argument("predictors", nargs="+", help="names of files in data/predictions/, without .parquet")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    paths = [PREDICTIONS_DIR / f"{name}.parquet" for name in args.predictors]
    missing = [path.name for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"no predictions in {PREDICTIONS_DIR} for {missing}; run `uv run backtest` first")

    predictions = with_split(pl.concat([pl.read_parquet(path) for path in paths]))
    scorable_rows = predictions.filter(pl.col("split").is_in(_REPORTED_SPLITS), pl.col("actual").is_not_null())
    kept = comparable(scorable_rows)
    left_out = scorable_rows.height - kept.height
    logger.info(f"left out {left_out} of {scorable_rows.height} predictions, as not every predictor made them")
    gameweeks = load_player_gameweeks(live_raw_dir=RAW_DIR)

    tables = {
        "By split": score(kept.drop("split"), gameweeks, by=["predictor", "horizon", "split"]),
        "By season": score(kept.drop("split"), gameweeks, by=["predictor", "horizon", "season"]),
        f"By position, {VALIDATE} only": score(
            kept.filter(pl.col("split") == VALIDATE).drop("split"), gameweeks, by=["predictor", "horizon", "position"]
        ),
    }
    with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=2, tbl_hide_dataframe_shape=True):
        for title, table in tables.items():
            groups = [
                column for column in table.columns if column not in ("rows", "rmse", "mae", "mean_error", "spearman")
            ]
            # The longest horizon first, as it matters most for transfers, and splits in the order they're used.
            order = [
                pl.col(column).replace_strict({split: i for i, split in enumerate(_REPORTED_SPLITS)})
                if column == "split"
                else pl.col(column)
                for column in groups
            ]
            print(f"\n{title}")
            print(table.sort(order, descending=[column == "horizon" for column in groups]))
