"""Walks the per-gameweek table forward, asking a predictor for each gameweek's predictions from earlier data only."""

import argparse
import io
import logging
from collections.abc import Callable

import polars as pl

from gaffer import storage
from gaffer.config import PREDICTIONS_DIR, RAW_DIR
from gaffer.history.gameweeks import TARGET_HORIZONS, load_player_gameweeks
from gaffer.history.schedule import count_upcoming_fixtures, load_played_schedule
from gaffer.predictors import rolling_points

logger = logging.getLogger(__name__)


# A predictor is given `history`, every per-gameweek row from before the gameweek it predicts, and
# `upcoming`, the players to predict with their fixture counts (UPCOMING_SCHEMA). It returns one
# row per player and horizon: code, horizon, prediction.
type Predictor = Callable[[pl.DataFrame, pl.DataFrame], pl.DataFrame]

# The predictors `backtest --predictor` can run, by the name their predictions are saved under.
PREDICTORS: dict[str, Predictor] = {"rolling-points": rolling_points.predict}

# The fixture counts come from the schedule as it was finally played. At the deadline a manager
# might not yet have known about a postponement or a rearranged double, so this is a small, known
# leak about when games happened, never about what happened in them. Likewise a player's fixtures
# follow the club they actually played for, so a January transfer is known before it happens.
# TODO(oksmith): Figure out if there's a better way to handle this, or the known leak is unavoidable.
_FIXTURE_COUNTS = [f"fixtures_next_{horizon}" for horizon in TARGET_HORIZONS]
UPCOMING_SCHEMA = ["season", "gameweek", "code", *_FIXTURE_COUNTS]

_PREDICTOR_OUTPUT_DTYPES = pl.Schema(
    {
        "code": pl.Int64(),
        "horizon": pl.Int64(),
        "prediction": pl.Float64(),
    }
)
PREDICTIONS_DTYPES = pl.Schema(
    {
        "season": pl.String(),
        "gameweek": pl.Int64(),
        "code": pl.Int64(),
        "horizon": pl.Int64(),
        "prediction": pl.Float64(),
        "actual": pl.Int64(),
        "predictor": pl.String(),
    }
)
PREDICTIONS_SCHEMA = list(PREDICTIONS_DTYPES)


def run_backtest(
    gameweeks: pl.DataFrame,
    predictor: Predictor,
    *,
    schedule: pl.DataFrame,
    name: str,
    include_earlier_seasons: bool = False,
) -> pl.DataFrame:
    """`predictor`'s predictions for every player at every gameweek, with the points they actually scored.

    At each gameweek the predictor sees only rows from before it: this season's, plus earlier
    seasons' when `include_earlier_seasons` is set. Its fixture counts come from `schedule`.
    """
    gameweeks = gameweeks.sort("season", "code", "gameweek")
    upcoming = count_upcoming_fixtures(schedule, gameweeks)

    predicted = []
    for season, gameweek in gameweeks.select("season", "gameweek").unique().sort("season", "gameweek").iter_rows():
        earlier_seasons = pl.col("season") < season if include_earlier_seasons else pl.lit(False)
        history = gameweeks.filter(earlier_seasons | ((pl.col("season") == season) & (pl.col("gameweek") < gameweek)))
        players = upcoming.filter(pl.col("season") == season, pl.col("gameweek") == gameweek)
        output = check_predictions(predictor(history, players), players, where=f"{season} GW{gameweek}")
        predicted.append(output.with_columns(pl.lit(season).alias("season"), pl.lit(gameweek).alias("gameweek")))
    if not predicted:
        return pl.DataFrame(schema=PREDICTIONS_DTYPES)

    actuals = gameweeks.unpivot(
        index=["season", "gameweek", "code"],
        on=[f"points_next_{horizon}" for horizon in TARGET_HORIZONS],
        variable_name="horizon",
        value_name="actual",
    ).with_columns(pl.col("horizon").str.extract(r"(\d+)$").cast(pl.Int64))
    return (
        pl.concat(predicted)
        .join(actuals, on=["season", "gameweek", "code", "horizon"], how="left")
        .with_columns(pl.lit(name).alias("predictor"))
        .select(PREDICTIONS_SCHEMA)
        .cast(PREDICTIONS_DTYPES)
    )


def check_predictions(output: pl.DataFrame, players: pl.DataFrame, *, where: str) -> pl.DataFrame:
    """The predictor's output, if it has exactly one prediction for each player and horizon."""
    if output.columns != list(_PREDICTOR_OUTPUT_DTYPES):
        raise ValueError(
            f"{where}: the predictor returned columns {output.columns}, expected {list(_PREDICTOR_OUTPUT_DTYPES)}"
        )
    output = output.cast(_PREDICTOR_OUTPUT_DTYPES)
    keys = ["code", "horizon"]
    duplicated = output.filter(pl.struct(keys).is_duplicated()).select(keys).unique()
    if not duplicated.is_empty():
        raise ValueError(f"{where}: more than one prediction for (code, horizon) {sorted(duplicated.rows())}")
    expected = players.select("code").join(
        pl.DataFrame({"horizon": TARGET_HORIZONS}, schema={"horizon": pl.Int64}), how="cross"
    )
    missing = expected.join(output, on=keys, how="anti")
    if not missing.is_empty():
        raise ValueError(f"{where}: no prediction for (code, horizon) {sorted(missing.rows())}")
    unexpected = output.join(expected, on=keys, how="anti").select(keys)
    if not unexpected.is_empty():
        raise ValueError(f"{where}: unexpected predictions for (code, horizon) {sorted(unexpected.rows())}")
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
