"""Predicts the gameweeks still to come, from `fetch-data`'s snapshot, and keeps every run.

Unlike a backtest, these predictions are made before the games are played, so once they are,
the saved runs are a genuinely out-of-sample record of each predictor.
"""

import argparse
import io
import logging
from datetime import datetime
from pathlib import Path

import polars as pl

from gaffer import storage
from gaffer.config import FPL_HISTORY_DIR, PREDICTIONS_DIR, RAW_DIR, UNDERSTAT_PLAYER_MATCHES_PATH
from gaffer.evaluation.backtest import (
    PREDICTIONS_DTYPES,
    PREDICTIONS_SCHEMA,
    PREDICTORS,
    build_checked_features,
    check_predictions,
)
from gaffer.fetch_data import FetchReport
from gaffer.history.gameweeks import load_player_gameweeks
from gaffer.history.live import LiveBootstrap, LiveGameweek, load_live_season
from gaffer.history.schedule import load_live_schedule, summarise_upcoming_fixtures
from gaffer.history.vaastav import SEASONS
from gaffer.predictors.predictor import Predictor

logger = logging.getLogger(__name__)


def first_gameweek_after(gameweeks: list[LiveGameweek], fetched_at: datetime) -> int | None:
    """The first gameweek whose deadline is after `fetched_at`, or None if every deadline has passed."""
    upcoming = [gameweek for gameweek in gameweeks if gameweek.deadline_time > fetched_at]
    return min(upcoming, key=lambda gameweek: gameweek.deadline_time).id if upcoming else None


def predict_upcoming(
    history: pl.DataFrame, schedule: pl.DataFrame, predictor: Predictor, *, gameweek: int, name: str
) -> pl.DataFrame:
    """`predictor`'s predictions at `gameweek` for every player in `schedule`, in the backtest's columns.

    `actual` is null, since the gameweeks haven't been played. The model isn't fitted first, so this
    is only for a predictor with nothing to fit.
    """
    players = schedule.select("season", pl.lit(gameweek, pl.Int64).alias("gameweek"), "code").unique(
        maintain_order=True
    )
    upcoming = summarise_upcoming_fixtures(schedule, players)
    features = build_checked_features(predictor.build_features, history, upcoming)
    output = check_predictions(predictor.create_model().predict(features), upcoming)
    return (
        output.with_columns(
            pl.lit(None).alias("actual"),
            pl.lit(name).alias("predictor"),
        )
        .select(PREDICTIONS_SCHEMA)
        .cast(PREDICTIONS_DTYPES)
    )


def run_predict(
    predictor_name: str,
    *,
    history_dir: Path = FPL_HISTORY_DIR,
    raw_dir: Path = RAW_DIR,
    understat_path: Path = UNDERSTAT_PLAYER_MATCHES_PATH,
    predictions_dir: Path = PREDICTIONS_DIR,
    seasons: tuple[str, ...] = SEASONS,
) -> Path:
    """Predict the first gameweek with a deadline after the snapshot was fetched, and save it.

    The history is every checked gameweek of `seasons`, with the live season from the snapshot.
    The run is saved under the snapshot's fetch time, and never overwrites an earlier run.
    """
    fetched_at = FetchReport.model_validate(storage.load_raw("fetch_report", raw_dir)).fetched_at
    path = predictions_dir / "upcoming" / predictor_name / f"{fetched_at.strftime('%Y-%m-%dT%H%M%SZ')}.parquet"
    if path.exists():
        raise FileExistsError(f"{path.name} already exists; take a fresh snapshot to predict again")

    gameweeks = LiveBootstrap.model_validate(storage.load_raw("bootstrap", raw_dir)).events
    gameweek = first_gameweek_after(gameweeks, fetched_at)
    if gameweek is None:
        raise ValueError(f"no gameweek left to predict in {load_live_season(raw_dir)}")

    history = load_player_gameweeks(history_dir, seasons, live_raw_dir=raw_dir, understat_path=understat_path)
    predictions = predict_upcoming(
        history, load_live_schedule(raw_dir), PREDICTORS[predictor_name], gameweek=gameweek, name=predictor_name
    )
    parquet = io.BytesIO()
    predictions.write_parquet(parquet)
    return storage.save_file(path, parquet.getvalue())


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict the next gameweek from the latest snapshot, and save it.")
    parser.add_argument("--predictor", required=True, choices=sorted(PREDICTORS))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    path = run_predict(args.predictor)
    logger.info(f"wrote predictions to {path}")
