"""What a predictor is: a function that builds its features, and a model that predicts from them."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import polars as pl

# Builds features from `history`, the per-gameweek rows without their targets, for `upcoming`, the
# player-gameweeks to predict with their fixture counts. It returns `upcoming` with its features
# added as columns.
#
# A backtest passes every gameweek at once, so `history` holds gameweeks after some of those in
# `upcoming`. Each row's features must use only gameweeks before its own; the backtest checks this.
type BuildFeatures = Callable[[pl.DataFrame, pl.DataFrame], pl.DataFrame]


class Model(Protocol):
    """Learns from some gameweeks' features and points, then predicts others. Any class with these methods is one."""

    def fit(self, rows: pl.DataFrame) -> None:
        """Learn from rows of features with their targets, `points_next_n`, which are null past a season's end."""
        ...

    def predict(self, rows: pl.DataFrame) -> pl.DataFrame:
        """One row per row of features and horizon: season, gameweek, code, horizon, prediction.

        A model that needs fitting first raises if it hasn't been.
        """
        ...


@dataclass(frozen=True)
class Predictor:
    """The features a model needs, and how to make an unfitted one."""

    build_features: BuildFeatures
    create_model: Callable[[], Model]
