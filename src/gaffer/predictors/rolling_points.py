"""The rolling-points baseline: recent points per fixture, times the fixtures coming up."""

import polars as pl

from gaffer.history.gameweeks import TARGET_HORIZONS

_WINDOW_GAMEWEEKS = 5


def predict(history: pl.DataFrame, upcoming: pl.DataFrame) -> pl.DataFrame:
    """Points per fixture over each player's last 5 gameweeks with a fixture, times their fixtures in each horizon.

    A player with fewer than 5 such gameweeks so far uses what there is. One with none, or a
    horizon with no fixture count (it runs past the season's end), gets a null prediction. The
    window looks only at the history it's given, so whether it reaches into earlier seasons is
    up to the backtest runner.
    """
    # Scoring per fixture, then multiplying by the fixtures coming up, is what lets doubles and
    # blanks count. A double gameweek predicts about twice a single, and a blank predicts 0. An
    # average per gameweek would blur the two together. The fixture counts come from the schedule
    # as finally played (see `gaffer.evaluation.backtest` for caveats on that).
    recent = (
        history.filter(pl.col("fixture_count") > 0)
        .sort("season", "gameweek", descending=True)
        .group_by("code", maintain_order=True)
        .head(_WINDOW_GAMEWEEKS)
    )
    rates = recent.group_by("code").agg(
        (pl.col("total_points").sum() / pl.col("fixture_count").sum()).alias("points_per_fixture")
    )
    with_rates = upcoming.join(rates, on="code", how="left")
    return pl.concat(
        [
            with_rates.select(
                "code",
                pl.lit(horizon, pl.Int64).alias("horizon"),
                (pl.col("points_per_fixture") * pl.col(f"fixtures_next_{horizon}")).alias("prediction"),
            )
            for horizon in TARGET_HORIZONS
        ]
    )
