"""Builds the per-season players table: one row per player per season, with full names and position."""

from pathlib import Path

import polars as pl

from gaffer.config import FPL_HISTORY_DIR
from gaffer.history.files import read_csv
from gaffer.history.vaastav import SEASONS, check_seasons

_POSITIONS = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}
# 2024-25's Assistant Manager chip added managers as element_type 5. They aren't players,
# and there's no sign that the chip is ever coming back. Drop them.
ASSISTANT_MANAGER = 5

# A season's players as a source gives them (players_raw.csv, or the live bootstrap's elements).
PLAYERS_SCHEMA = pl.Schema(
    {
        "id": pl.Int64(),
        "code": pl.Int64(),
        "element_type": pl.Int64(),
        "first_name": pl.String(),
        "second_name": pl.String(),
        "web_name": pl.String(),
    }
)
PLAYER_SEASONS_SCHEMA = ["season", "code", "element", "first_name", "second_name", "web_name", "position"]


def load_player_seasons(history_dir: Path = FPL_HISTORY_DIR, seasons: tuple[str, ...] = SEASONS) -> pl.DataFrame:
    """One row per player per season, for each of `seasons`, keyed on (season, code)."""
    check_seasons(seasons)
    return pl.concat([build_player_seasons(season, read_season_players(history_dir, season)) for season in seasons])


def read_season_players(history_dir: Path, season: str) -> pl.DataFrame:
    """A vaastav season's players_raw.csv, in PLAYERS_SCHEMA."""
    return read_csv(
        (history_dir / season / "players_raw.csv").read_text(encoding="utf-8"),
        label=f"{season}/players_raw.csv",
        dtypes=PLAYERS_SCHEMA,
    )


def build_player_seasons(season: str, players: pl.DataFrame) -> pl.DataFrame:
    """One season's players table from its players, whatever their source. Assistant managers are left out.

    Names are kept as FPL gives them, accents and all.

    Raises
    ------
    ValueError
        If `players` doesn't have PLAYERS_SCHEMA, or has an unknown element_type.
    """
    if players.schema != PLAYERS_SCHEMA:
        raise ValueError(f"{season}: players has schema {dict(players.schema)}, expected {dict(PLAYERS_SCHEMA)}")
    return (
        player_positions(players, season)
        .filter(pl.col("position").is_not_null())
        .with_columns(pl.lit(season).alias("season"))
        .select(PLAYER_SEASONS_SCHEMA)
    )


def player_positions(players: pl.DataFrame, season: str) -> pl.DataFrame:
    """Each player's element, code, names and position. Assistant managers get a null position."""
    unknown = players.filter(~pl.col("element_type").is_in([*_POSITIONS, ASSISTANT_MANAGER]))
    if not unknown.is_empty():
        player = unknown.row(0, named=True)
        raise ValueError(f"{season}: unknown element_type {player['element_type']} for player {player['id']}")
    return players.select(
        pl.col("id").alias("element"),
        "code",
        "first_name",
        "second_name",
        "web_name",
        pl.col("element_type").replace_strict(_POSITIONS, default=None, return_dtype=pl.String).alias("position"),
    )
