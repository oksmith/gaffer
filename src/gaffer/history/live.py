"""Builds the live season's per-fixture table from `fetch-data`'s snapshot, in the same schema as vaastav's seasons."""

import logging
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import polars as pl
from pydantic import BaseModel, Field, TypeAdapter

from gaffer import storage
from gaffer.config import FPL_HISTORY_DIR, RAW_DIR
from gaffer.history.fixtures import (
    GAMEWEEK_ROWS_SCHEMA,
    TEAM_NAMES_SCHEMA,
    build_season_fixtures,
    load_player_fixtures,
)
from gaffer.history.players import PLAYERS_SCHEMA, build_player_seasons, load_player_seasons
from gaffer.history.vaastav import SEASONS

logger = logging.getLogger(__name__)


class LivePlayer(BaseModel, frozen=True, extra="ignore"):
    """The fields we read off each bootstrap element (player)."""

    id: int
    code: int
    element_type: int
    first_name: str
    second_name: str
    web_name: str
    # The player's current team.
    team: int


class LiveTeam(BaseModel, frozen=True, extra="ignore"):
    """The fields we read off each bootstrap team."""

    id: int
    name: str


class LiveGameweek(BaseModel, frozen=True, extra="ignore"):
    """The fields we read off each bootstrap event (gameweek)."""

    id: int
    deadline_time: datetime
    # Set once FPL has finished its post-gameweek checks, so points and bonus are confirmed.
    data_checked: bool


class LiveBootstrap(BaseModel, frozen=True, extra="ignore"):
    """The bootstrap fields we read."""

    elements: list[LivePlayer]
    teams: list[LiveTeam]
    events: list[LiveGameweek]


class LiveFixtureStats(BaseModel, frozen=True, extra="ignore"):
    """One entry of an element-summary's history: a player's stats in one fixture.

    These are the same columns as vaastav's merged_gw.csv, which vaastav builds from this endpoint.
    The API sends decimals as strings, which validation parses.
    """

    element: int
    fixture: int
    gw: int = Field(alias="round")
    kickoff_time: datetime
    opponent_team: int
    was_home: bool
    team_h_score: int | None
    team_a_score: int | None
    minutes: int
    total_points: int
    goals_scored: int
    assists: int
    clean_sheets: int
    goals_conceded: int
    own_goals: int
    penalties_saved: int
    penalties_missed: int
    yellow_cards: int
    red_cards: int
    saves: int
    bonus: int
    bps: int
    influence: float
    creativity: float
    threat: float
    ict_index: float
    value: int
    selected: int
    transfers_in: int
    transfers_out: int
    transfers_balance: int
    starts: int
    expected_goals: float
    expected_assists: float
    expected_goal_involvements: float
    expected_goals_conceded: float
    defensive_contribution: int
    tackles: int
    recoveries: int
    clearances_blocks_interceptions: int


class LiveFixture(BaseModel, frozen=True, extra="ignore"):
    """The fields we read off each entry of fixtures.json."""

    id: int
    # None for a postponed fixture that hasn't been given a new gameweek yet.
    event: int | None
    team_h: int
    team_a: int
    kickoff_time: datetime | None
    # FPL's difficulty rating (1 to 5) for each side: team_h_difficulty is how hard the
    # fixture is for the home team.
    team_h_difficulty: int
    team_a_difficulty: int


class LiveElementSummary(BaseModel, frozen=True, extra="ignore"):
    """The element-summary fields we read."""

    history: list[LiveFixtureStats]


_element_summaries = TypeAdapter(dict[int, LiveElementSummary])


def load_live_player_fixtures(raw_dir: Path = RAW_DIR) -> pl.DataFrame:
    """The live season's per-fixture table, for the gameweeks FPL has finished checking."""
    bootstrap = LiveBootstrap.model_validate(storage.load_raw("bootstrap", raw_dir))
    summaries = _element_summaries.validate_python(storage.load_raw("element_summaries", raw_dir))

    season = _season(bootstrap.events)
    checked = {gameweek.id for gameweek in bootstrap.events if gameweek.data_checked}
    rows = pl.DataFrame(
        [stats.model_dump() for summary in summaries.values() for stats in summary.history],
        schema=GAMEWEEK_ROWS_SCHEMA,
    )
    unchecked = rows.filter(~pl.col("gw").is_in(checked))
    if not unchecked.is_empty():
        gameweeks = sorted(set(unchecked.get_column("gw")))
        logger.info(f"dropped {unchecked.height} rows from gameweeks FPL hasn't finished checking: {gameweeks}")

    team_names = pl.DataFrame(
        [(team.id, team.name) for team in bootstrap.teams], schema=TEAM_NAMES_SCHEMA, orient="row"
    )
    return build_season_fixtures(
        season,
        gameweeks=rows.filter(pl.col("gw").is_in(checked)),
        players=_players(bootstrap),
        team_names=team_names,
    )


def load_combined_player_fixtures(
    history_dir: Path = FPL_HISTORY_DIR, seasons: tuple[str, ...] = SEASONS, *, live_raw_dir: Path | None = None
) -> pl.DataFrame:
    """The per-fixture table for `seasons`.

    Seasons come from vaastav, except that with `live_raw_dir` (`fetch-data`'s snapshot) the live
    season comes from the snapshot instead, which is fresher than vaastav's pinned copy.
    """
    return _combine(load_player_fixtures, load_live_player_fixtures, history_dir, seasons, live_raw_dir)


def load_live_season(raw_dir: Path = RAW_DIR) -> str:
    """The season `fetch-data`'s snapshot is from, e.g. "2026-27"."""
    return _season(LiveBootstrap.model_validate(storage.load_raw("bootstrap", raw_dir)).events)


def _season(gameweeks: list[LiveGameweek]) -> str:
    """The season the snapshot is from, e.g. "2026-27", from the year of GW1's deadline."""
    start = min(gameweeks, key=lambda gameweek: gameweek.id).deadline_time.year
    season = f"{start}-{(start + 1) % 100:02d}"
    if season not in SEASONS:
        raise ValueError(f"unknown season {season!r}; expected one of {', '.join(SEASONS)}")
    return season


def load_live_player_seasons(raw_dir: Path = RAW_DIR) -> pl.DataFrame:
    """The live season's players table, from the bootstrap."""
    bootstrap = LiveBootstrap.model_validate(storage.load_raw("bootstrap", raw_dir))
    return build_player_seasons(_season(bootstrap.events), _players(bootstrap))


def load_combined_player_seasons(
    history_dir: Path = FPL_HISTORY_DIR, seasons: tuple[str, ...] = SEASONS, *, live_raw_dir: Path | None = None
) -> pl.DataFrame:
    """The players table for `seasons`, with the live season from `live_raw_dir` when it's given.

    See `load_combined_player_fixtures`.
    """
    return _combine(load_player_seasons, load_live_player_seasons, history_dir, seasons, live_raw_dir)


def _combine(
    load_vaastav: Callable[[Path, tuple[str, ...]], pl.DataFrame],
    load_live: Callable[[Path], pl.DataFrame],
    history_dir: Path,
    seasons: tuple[str, ...],
    live_raw_dir: Path | None,
) -> pl.DataFrame:
    """One table for `seasons`: vaastav's seasons, plus the live season from `live_raw_dir` in place of vaastav's."""
    if not seasons:
        raise ValueError("no seasons given")

    if live_raw_dir is None:
        return load_vaastav(history_dir, seasons)

    live_season = load_live_season(live_raw_dir)
    vaastav_seasons = tuple(season for season in seasons if season != live_season)
    tables = [load_vaastav(history_dir, vaastav_seasons)] if vaastav_seasons else []
    if live_season in seasons:
        tables.append(load_live(live_raw_dir))

    # Get combined tables from historic (vaastav) and current (live) season data
    return pl.concat(tables)


def _players(bootstrap: LiveBootstrap) -> pl.DataFrame:
    """The bootstrap's players, in PLAYERS_SCHEMA."""
    return pl.DataFrame(
        [player.model_dump(include=set(PLAYERS_SCHEMA)) for player in bootstrap.elements], schema=PLAYERS_SCHEMA
    )
