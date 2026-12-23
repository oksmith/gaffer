"""Fits a predictor's model on the train seasons, and predicts every gameweek from earlier data only."""

import argparse
import io
import logging
from collections.abc import Sequence

import polars as pl
from polars.testing import assert_frame_equal

from gaffer import storage
from gaffer.config import PREDICTIONS_DIR, RAW_DIR
from gaffer.evaluation.splits import TRAIN, with_split
from gaffer.history.gameweeks import TARGET_HORIZONS, load_player_gameweeks
from gaffer.history.schedule import load_played_schedule, summarise_upcoming_fixtures
from gaffer.predictors import rolling_points
from gaffer.predictors.predictor import BuildFeatures, Predictor

logger = logging.getLogger(__name__)

# The predictors `backtest --predictor` can run, by the name their predictions are saved under.
PREDICTORS: dict[str, Predictor] = {
    "rolling-points": Predictor(
        build_features=rolling_points.build_features(5), create_model=rolling_points.RollingPoints
    ),
    "rolling-points-3": Predictor(
        build_features=rolling_points.build_features(3), create_model=rolling_points.RollingPoints
    ),
}

# The fixture counts come from the schedule as it was finally played. At the deadline a manager
# might not yet have known about a postponement or a rearranged double, so this is a small, known
# leak about when games happened, never about what happened in them. Likewise a player's fixtures
# follow the club they actually played for, so a January transfer is known before it happens.
# TODO(oksmith): Figure out if there's a better way to handle this, or the known leak is unavoidable.
_UPCOMING_FIXTURES = [
    f"{summary}_next_{horizon}" for summary in ("fixtures", "difficulty") for horizon in TARGET_HORIZONS
]
_KEYS = ["season", "gameweek", "code"]
UPCOMING_SCHEMA = [*_KEYS, *_UPCOMING_FIXTURES]
_TARGETS = [f"points_next_{horizon}" for horizon in TARGET_HORIZONS]
# A backtest checks features for leaks at these gameweeks of every season: early, middle and last.
_LEAKAGE_CHECK_GAMEWEEKS = (2, 19, 38)
# Rebuilding a feature from fewer rows can change its float rounding, but nothing more.
_ROUNDING_TOLERANCE = 1e-9

_MODEL_OUTPUT_DTYPES = pl.Schema(
    {
        "season": pl.String(),
        "gameweek": pl.Int64(),
        "code": pl.Int64(),
        "horizon": pl.Int64(),
        "prediction": pl.Float64(),
    }
)
PREDICTIONS_DTYPES = pl.Schema({**_MODEL_OUTPUT_DTYPES, "actual": pl.Int64(), "predictor": pl.String()})
PREDICTIONS_SCHEMA = list(PREDICTIONS_DTYPES)


def run_backtest(gameweeks: pl.DataFrame, predictor: Predictor, *, schedule: pl.DataFrame, name: str) -> pl.DataFrame:
    """`predictor`'s predictions for every player at every gameweek, with the points they actually scored.

    Its model is fitted once, on the train seasons. Predictions for those seasons are included, but
    the model has seen their points, so they flatter it. Upcoming fixtures come from `schedule`.

    Raises
    ------
    ValueError
        If the features use anything from the gameweek they're for or later, or the model doesn't
        give exactly one prediction for each row and horizon.
    """
    upcoming = summarise_upcoming_fixtures(schedule, gameweeks)
    to_check = gameweeks.filter(pl.col("gameweek").is_in(_LEAKAGE_CHECK_GAMEWEEKS)).select("season", "gameweek")
    check_no_leakage(predictor.build_features, gameweeks, upcoming, gameweeks=sorted(to_check.unique().rows()))

    features = build_checked_features(predictor.build_features, gameweeks, upcoming)
    model = predictor.create_model()
    with_targets = with_split(features).join(gameweeks.select(*_KEYS, *_TARGETS), on=_KEYS)
    model.fit(with_targets.filter(pl.col("split") == TRAIN).drop("split"))
    predictions = check_predictions(model.predict(features), upcoming)

    actuals = gameweeks.unpivot(index=_KEYS, on=_TARGETS, variable_name="horizon", value_name="actual").with_columns(
        pl.col("horizon").str.extract(r"(\d+)$").cast(pl.Int64)
    )
    return (
        predictions.join(actuals, on=[*_KEYS, "horizon"], how="left")
        .with_columns(pl.lit(name).alias("predictor"))
        .select(PREDICTIONS_SCHEMA)
        .cast(PREDICTIONS_DTYPES)
        .sort(*_KEYS, "horizon")
    )


def build_checked_features(
    build_features: BuildFeatures, gameweeks: pl.DataFrame, upcoming: pl.DataFrame
) -> pl.DataFrame:
    """`upcoming` with `build_features`' columns added.

    The targets are taken out of `gameweeks` first: an earlier gameweek's `points_next_5` holds
    points from the gameweek being predicted.
    """
    features = build_features(gameweeks.drop(_TARGETS, strict=False), upcoming)
    missing = [column for column in upcoming.columns if column not in features.columns]
    if missing or not features.select(upcoming.columns).sort(_KEYS).equals(upcoming.sort(_KEYS)):
        raise ValueError("build_features must return `upcoming`'s rows with columns added, and change nothing else")
    return features


def check_no_leakage(
    build_features: BuildFeatures,
    history: pl.DataFrame,
    upcoming: pl.DataFrame,
    *,
    gameweeks: Sequence[tuple[str, int]],
) -> None:
    """Raise if the features for any of `gameweeks` (season, gameweek) use anything from it or later.

    Each gameweek's features are built again from only the rows before it, as they would be live,
    and must come out the same as when they're built with every other gameweek's.
    """
    together = build_checked_features(build_features, history, upcoming)
    for season, gameweek in gameweeks:
        at_gameweek = (pl.col("season") == season) & (pl.col("gameweek") == gameweek)
        before = (pl.col("season") < season) | ((pl.col("season") == season) & (pl.col("gameweek") < gameweek))
        alone = build_checked_features(build_features, history.filter(before), upcoming.filter(at_gameweek))
        try:
            assert_frame_equal(
                together.filter(at_gameweek),
                alone,
                check_row_order=False,
                rel_tol=_ROUNDING_TOLERANCE,
                abs_tol=_ROUNDING_TOLERANCE,
            )
        except AssertionError as exc:
            raise ValueError(
                f"features leak: {season} GW{gameweek}'s change when later gameweeks are removed: {exc}"
            ) from exc


def check_predictions(output: pl.DataFrame, rows: pl.DataFrame) -> pl.DataFrame:
    """The model's output, if it has exactly one prediction for each of `rows` and horizon."""
    if set(output.columns) != set(_MODEL_OUTPUT_DTYPES):
        raise ValueError(f"the model returned columns {output.columns}, expected {list(_MODEL_OUTPUT_DTYPES)}")
    output = output.select(list(_MODEL_OUTPUT_DTYPES)).cast(_MODEL_OUTPUT_DTYPES)
    keys = [*_KEYS, "horizon"]
    expected = rows.select(_KEYS).join(
        pl.DataFrame({"horizon": TARGET_HORIZONS}, schema={"horizon": pl.Int64}), how="cross"
    )
    problems = {
        "more than one prediction": output.filter(pl.struct(keys).is_duplicated()).select(keys).unique(),
        "no prediction": expected.join(output, on=keys, how="anti"),
        "unexpected predictions": output.join(expected, on=keys, how="anti").select(keys),
    }
    for problem, found in problems.items():
        if not found.is_empty():
            raise ValueError(
                f"{problem} for {found.height} rows, such as {found.sort(keys).row(0)} (season, gameweek, code, horizon)"
            )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtest a predictor over every season and save its predictions.")
    parser.add_argument("--predictor", required=True, choices=sorted(PREDICTORS))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    # The live season comes from the `fetch-data` snapshot, so predictions run up to the latest gameweek
    # where data has been checked and bonus points confirmed.
    gameweeks = load_player_gameweeks(live_raw_dir=RAW_DIR)
    schedule = load_played_schedule(live_raw_dir=RAW_DIR)
    predictions = run_backtest(gameweeks, PREDICTORS[args.predictor], schedule=schedule, name=args.predictor)

    parquet = io.BytesIO()
    predictions.write_parquet(parquet)
    path = storage.save_file(PREDICTIONS_DIR / f"{args.predictor}.parquet", parquet.getvalue())
    logger.info(f"wrote {predictions.height} predictions to {path}")
