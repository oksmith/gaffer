"""The rolling-points baseline: recent points per fixture, times the fixtures coming up."""

import polars as pl

from gaffer.history.gameweeks import TARGET_HORIZONS
from gaffer.predictors.predictor import BuildFeatures


def build_features(window_gameweeks: int) -> BuildFeatures:
    """Features with `points_per_fixture`, over a player's last `window_gameweeks` with a fixture that season.

    A player with fewer such gameweeks so far uses what there is. One with none gets a null.
    """

    def over_window(column: str) -> pl.Expr:
        return pl.col(column).rolling_sum(window_gameweeks, min_samples=1)

    def build(history: pl.DataFrame, upcoming: pl.DataFrame) -> pl.DataFrame:
        player_season = ["season", "code"]
        points_per_fixture = over_window("total_points") / over_window("fixture_count")
        rates = (
            history.filter(pl.col("fixture_count") > 0)
            .sort("gameweek")
            .select(*player_season, "gameweek", points_per_fixture.over(player_season).alias("points_per_fixture"))
        )
        return upcoming.sort("gameweek").join_asof(
            rates,
            on="gameweek",
            by=player_season,
            strategy="backward",
            allow_exact_matches=False,
            check_sortedness=False,
        )

    return build


class RollingPoints:
    """Predicts points per fixture times the fixtures in each horizon. There's nothing to fit."""

    def fit(self, rows: pl.DataFrame) -> None:
        pass

    def predict(self, rows: pl.DataFrame) -> pl.DataFrame:
        """A horizon with no fixture count (it runs past the season's end) gets a null prediction."""
        # Scoring per fixture, then multiplying by the fixtures coming up, is what lets doubles and
        # blanks count. A double gameweek predicts about twice a single, and a blank predicts 0. An
        # average per gameweek would blur the two together. The fixture counts come from the schedule
        # as finally played (see `gaffer.evaluation.backtest` for caveats on that).
        return pl.concat(
            [
                rows.select(
                    "season",
                    "gameweek",
                    "code",
                    pl.lit(horizon, pl.Int64).alias("horizon"),
                    (pl.col("points_per_fixture") * pl.col(f"fixtures_next_{horizon}")).alias("prediction"),
                )
                for horizon in TARGET_HORIZONS
            ]
        )
