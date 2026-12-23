"""Builds small schedules for tests that only care about fixture counts."""

import polars as pl


def schedule_from_counts(gameweeks: pl.DataFrame) -> pl.DataFrame:
    """A row per fixture in per-gameweek rows' `fixture_count`, with only the columns fixture counts read.

    Every fixture is unrated, so its difficulty is null.
    """
    return (
        gameweeks.filter(pl.col("fixture_count") > 0)
        .select("season", "gameweek", "code", pl.int_ranges("fixture_count").alias("fixture"))
        .explode("fixture")
        .select("season", "gameweek", "code", pl.lit(None, pl.Int64).alias("difficulty"))
    )
