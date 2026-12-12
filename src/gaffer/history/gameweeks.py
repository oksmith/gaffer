"""Builds the per-gameweek table, one row per player per gameweek, and the prediction targets."""

from pathlib import Path

import polars as pl

from gaffer.config import FPL_HISTORY_DIR
from gaffer.history.fixtures import load_player_fixtures
from gaffer.history.live import load_live_player_fixtures, load_live_season
from gaffer.history.vaastav import SEASONS

# Constant within a player's season, so a blank gameweek carries them over from the last fixture.
_PLAYER_SEASON_COLUMNS = ["interrupted_season", "element", "web_name", "position"]
_SUMMED_COLUMNS = [
    "minutes",
    "starts",
    "total_points",
    "goals_scored",
    "assists",
    "clean_sheets",
    "goals_conceded",
    "own_goals",
    "penalties_saved",
    "penalties_missed",
    "yellow_cards",
    "red_cards",
    "saves",
    "bonus",
    "bps",
    "influence",
    "creativity",
    "threat",
    "ict_index",
    "opta_xg",
    "opta_xa",
    "opta_xgi",
    "opta_xgc",
    "defcon",
    "tackles",
    "recoveries",
    "clearances_blocks_interceptions",
]
# Set once per gameweek, so a double's fixtures agree on them, and a blank has none.
_GAMEWEEK_COLUMNS = ["price", "selected", "transfers_in", "transfers_out", "transfers_balance"]
TARGET_HORIZONS = (1, 3, 5)

PLAYER_GAMEWEEKS_SCHEMA = [
    "season",
    "gameweek",
    "code",
    *_PLAYER_SEASON_COLUMNS,
    "team_id",
    "team_name",
    "fixture_count",
    *_SUMMED_COLUMNS,
    *_GAMEWEEK_COLUMNS,
    *(f"points_next_{horizon}" for horizon in TARGET_HORIZONS),
]


def load_player_gameweeks(
    history_dir: Path = FPL_HISTORY_DIR, seasons: tuple[str, ...] = SEASONS, *, live_raw_dir: Path | None = None
) -> pl.DataFrame:
    """One row per player per gameweek, from their first fixture to the end of the season, with targets.

    A double's fixtures are summed and a blank has no fixtures. `points_next_n` is the points from
    this gameweek and the n - 1 after it, null when that runs past the season's last gameweek.
    Seasons come from vaastav, except that with `live_raw_dir` (`fetch-data`'s snapshot) the live
    season comes from the snapshot instead, which is fresher than vaastav's pinned copy.
    """
    if not seasons:
        raise ValueError("no seasons given")

    if live_raw_dir is None:
        fixtures = load_player_fixtures(history_dir, seasons)
    else:
        live_season = load_live_season(live_raw_dir)
        vaastav_seasons = tuple(season for season in seasons if season != live_season)
        tables = [load_player_fixtures(history_dir, vaastav_seasons)] if vaastav_seasons else []
        if live_season in seasons:
            tables.append(load_live_player_fixtures(live_raw_dir))

        # Get combined fixtures from historic (vaastav) and current (live) season data
        fixtures = pl.concat(tables)

    keys = ["season", "code", "gameweek"]
    played = (
        fixtures.sort("kickoff_time", "fixture_id")
        .group_by(keys)
        .agg(
            pl.len().cast(pl.Int64).alias("fixture_count"),
            *(pl.col(column).last() for column in [*_PLAYER_SEASON_COLUMNS, "team_id", "team_name"]),
            *(_sum_keeping_null(column) for column in _SUMMED_COLUMNS),
            *(pl.col(column).first() for column in _GAMEWEEK_COLUMNS),
        )
    )

    season_end = fixtures.group_by("season").agg(pl.col("gameweek").max().alias("last_gameweek"))
    every_gameweek = (
        fixtures.group_by("season", "code")
        .agg(pl.col("gameweek").min().alias("first_gameweek"))
        .join(season_end, on="season")
        .select("season", "code", pl.int_ranges("first_gameweek", pl.col("last_gameweek") + 1).alias("gameweek"))
        .explode("gameweek")
        .cast({"gameweek": pl.Int64})
    )

    player_season = ["season", "code"]
    gameweeks = (
        every_gameweek.join(played, on=keys, how="left")
        .sort(keys)
        .with_columns(pl.col("fixture_count").fill_null(0))
        .with_columns(
            *(pl.col(column).forward_fill().over(player_season) for column in _PLAYER_SEASON_COLUMNS),
            pl.col("team_id", "team_name").forward_fill().over(player_season),
            *(_zero_on_blank_if_the_season_has_it(column) for column in _SUMMED_COLUMNS),
        )
    )
    targets = [
        sum_over_next_gameweeks("total_points", horizon).alias(f"points_next_{horizon}") for horizon in TARGET_HORIZONS
    ]
    return gameweeks.with_columns(targets).select(PLAYER_GAMEWEEKS_SCHEMA)


def sum_over_next_gameweeks(column: str, horizon: int) -> pl.Expr:
    """The sum of `column` over this gameweek and the `horizon` - 1 after it, for a table sorted by gameweek.

    Null when the window runs past the season's last gameweek.
    """
    # Every player's rows run without gaps to the season's last gameweek, so a window of n rows
    # starting here is the next n gameweeks, and it's incomplete (null) when it runs past the end.
    return pl.col(column).rolling_sum(horizon).shift(1 - horizon).over("season", "code")


def _sum_keeping_null(column: str) -> pl.Expr:
    """The sum of a stat across a gameweek's fixtures, null if the season doesn't have the stat."""
    return pl.when(pl.col(column).is_null().all()).then(None).otherwise(pl.col(column).sum()).alias(column)


def _zero_on_blank_if_the_season_has_it(column: str) -> pl.Expr:
    season_has_it = pl.col(column).is_not_null().any().over("season")
    return (
        pl.when(pl.col("fixture_count") == 0)
        .then(pl.when(season_has_it).then(0))
        .otherwise(pl.col(column))
        .alias(column)
    )
