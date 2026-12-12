"""Loads vaastav's FPL history into one table of one row per player per fixture, for every season."""

from collections.abc import Mapping
from pathlib import Path

import polars as pl

from gaffer.config import FPL_HISTORY_DIR
from gaffer.history.vaastav import SEASONS

# merged_gw.csv for these seasons is encoded as latin-1, so accented player names (é is the single
# byte 0xE9) are not valid UTF-8 and decoding them as UTF-8 fails. Every other vaastav file is UTF-8.
_LATIN_1_SEASONS = frozenset({"2016-17", "2017-18", "2018-19"})
_POSITIONS = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}
# 2024-25's Assistant Manager chip added managers as element_type 5. They aren't players,
# and there's no sign that the chip is ever coming back. Drop them.
_ASSISTANT_MANAGER = 5
# FPL numbered 2019-20's post-lockdown gameweeks 39 to 47 in place of 30 to 38.
_INTERRUPTED_SEASON = "2019-20"
_LAST_GAMEWEEK = 38
_RESTART_GAMEWEEK_OFFSET = 9
_PRICE_UNITS_PER_MILLION = 10

PLAYER_FIXTURES_SCHEMA = [
    "season",
    "gameweek",
    "fixture_id",
    "kickoff_time",
    "interrupted_season",
    "code",
    "element",
    "web_name",
    "position",
    "team_id",
    "team_name",
    "opponent_id",
    "opponent_name",
    "is_home",
    "team_h_score",
    "team_a_score",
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
    "price",
    "selected",
    "transfers_in",
    "transfers_out",
    "transfers_balance",
]


# The merged_gw.csv columns we read, by their CSV header.
_GAMEWEEK_DTYPES: dict[str, pl.DataType] = {
    "element": pl.Int64(),
    "fixture": pl.Int64(),
    "GW": pl.Int64(),
    "kickoff_time": pl.Datetime("us", "UTC"),
    "opponent_team": pl.Int64(),
    "was_home": pl.Boolean(),
    "team_h_score": pl.Int64(),
    "team_a_score": pl.Int64(),
    "minutes": pl.Int64(),
    "total_points": pl.Int64(),
    "goals_scored": pl.Int64(),
    "assists": pl.Int64(),
    "clean_sheets": pl.Int64(),
    "goals_conceded": pl.Int64(),
    "own_goals": pl.Int64(),
    "penalties_saved": pl.Int64(),
    "penalties_missed": pl.Int64(),
    "yellow_cards": pl.Int64(),
    "red_cards": pl.Int64(),
    "saves": pl.Int64(),
    "bonus": pl.Int64(),
    "bps": pl.Int64(),
    "influence": pl.Float64(),
    "creativity": pl.Float64(),
    "threat": pl.Float64(),
    "ict_index": pl.Float64(),
    "value": pl.Int64(),
    "selected": pl.Int64(),
    "transfers_in": pl.Int64(),
    "transfers_out": pl.Int64(),
    "transfers_balance": pl.Int64(),
}
# Stats only some seasons have. They're null in the seasons without them.
_LATER_GAMEWEEK_DTYPES: dict[str, pl.DataType] = {
    "starts": pl.Int64(),
    "expected_goals": pl.Float64(),
    "expected_assists": pl.Float64(),
    "expected_goal_involvements": pl.Float64(),
    "expected_goals_conceded": pl.Float64(),
    "defensive_contribution": pl.Int64(),
    "tackles": pl.Int64(),
    "recoveries": pl.Int64(),
    "clearances_blocks_interceptions": pl.Int64(),
}
# A fixture that was never played has no score.
_UNPLAYED_EMPTY_COLUMNS = frozenset({"team_h_score", "team_a_score"})
_PLAYER_DTYPES: dict[str, pl.DataType] = {
    "id": pl.Int64(),
    "code": pl.Int64(),
    "element_type": pl.Int64(),
    "web_name": pl.String(),
}
_TEAM_DTYPES: dict[str, pl.DataType] = {"id": pl.Int64(), "name": pl.String()}
# master_team_list.csv names the teams of seasons without a teams.csv.
_TEAM_LIST_DTYPES: dict[str, pl.DataType] = {"season": pl.String(), "team": pl.Int64(), "team_name": pl.String()}

# What `build_season_fixtures` takes, whatever the source: each player's per-fixture rows (as in
# merged_gw.csv, with the gameweek as `gw`), the season's players, and its team names.
GAMEWEEK_ROWS_SCHEMA = pl.Schema(
    {
        ("gw" if column == "GW" else column): dtype
        for column, dtype in (_GAMEWEEK_DTYPES | _LATER_GAMEWEEK_DTYPES).items()
    }
)
PLAYERS_SCHEMA = pl.Schema(_PLAYER_DTYPES)
TEAM_NAMES_SCHEMA = pl.Schema({"team_id": pl.Int64(), "team_name": pl.String()})


def load_player_fixtures(history_dir: Path = FPL_HISTORY_DIR, seasons: tuple[str, ...] = SEASONS) -> pl.DataFrame:
    """One row per player per played fixture, for each of `seasons`, keyed on (season, code, fixture_id)."""
    if not seasons:
        raise ValueError("no seasons given")
    for season in seasons:
        if season not in SEASONS:
            raise ValueError(f"unknown season {season!r}; expected one of {', '.join(SEASONS)}")
    return pl.concat([_load_season(history_dir, season) for season in seasons])


def _load_season(history_dir: Path, season: str) -> pl.DataFrame:
    season_dir = history_dir / season
    encoding = "latin-1" if season in _LATIN_1_SEASONS else "utf-8"
    gameweeks = _read_csv(
        (season_dir / "gws" / "merged_gw.csv").read_bytes().decode(encoding),
        label=f"{season}/gws/merged_gw.csv",
        dtypes=_GAMEWEEK_DTYPES,
        later_dtypes=_LATER_GAMEWEEK_DTYPES,
        may_be_empty=_UNPLAYED_EMPTY_COLUMNS,
    ).rename({"GW": "gw"})
    players = _read_csv(
        (season_dir / "players_raw.csv").read_text(encoding="utf-8"),
        label=f"{season}/players_raw.csv",
        dtypes=_PLAYER_DTYPES,
    )
    return build_season_fixtures(
        season, gameweeks=gameweeks, players=players, team_names=_team_names(history_dir, season)
    )


def build_season_fixtures(
    season: str, *, gameweeks: pl.DataFrame, players: pl.DataFrame, team_names: pl.DataFrame
) -> pl.DataFrame:
    """One season's per-fixture table from its validated rows, players and team names, whatever their source.

    Raises
    ------
    ValueError
        If an input doesn't have its schema (GAMEWEEK_ROWS_SCHEMA, PLAYERS_SCHEMA, TEAM_NAMES_SCHEMA),
        or the rows break a rule: conflicting duplicates, a player or team with no record, a fixture
        with rows for only one side, or an unknown element_type.
    """
    for name, table, schema in (
        ("gameweeks", gameweeks, GAMEWEEK_ROWS_SCHEMA),
        ("players", players, PLAYERS_SCHEMA),
        ("team_names", team_names, TEAM_NAMES_SCHEMA),
    ):
        if table.schema != schema:
            raise ValueError(f"{season}: {name} has schema {dict(table.schema)}, expected {dict(schema)}")

    played = gameweeks.filter(pl.col("team_h_score").is_not_null())
    played = played.unique(maintain_order=True)
    conflicting = played.filter(pl.struct("element", "fixture").is_duplicated())
    if not conflicting.is_empty():
        pairs = sorted(set(conflicting.select("element", "fixture").rows()))
        raise ValueError(f"{season}: conflicting rows for (element, fixture) {pairs}")

    with_teams = played.join(_teams_by_side(played, season), on=["fixture", "was_home"], how="left")
    with_players = with_teams.join(_positions(players, season), on="element", how="left")
    missing = with_players.filter(pl.col("code").is_null())
    if not missing.is_empty():
        elements = sorted(set(missing.get_column("element")))
        raise ValueError(f"{season}: no player record for elements {elements}")

    named = with_players.join(team_names, on="team_id", how="left").join(
        team_names.rename({"team_id": "opponent_team", "team_name": "opponent_name"}), on="opponent_team", how="left"
    )
    unnamed = named.filter(pl.col("team_name").is_null()).get_column("team_id").to_list()
    unnamed += named.filter(pl.col("opponent_name").is_null()).get_column("opponent_team").to_list()
    if unnamed:
        raise ValueError(f"{season}: no name for team ids {sorted(set(unnamed))}")

    return _with_season(named.filter(pl.col("position").is_not_null()), season).select(PLAYER_FIXTURES_SCHEMA)


def _read_csv(
    text: str,
    label: str,
    dtypes: Mapping[str, pl.DataType],
    later_dtypes: Mapping[str, pl.DataType] | None = None,
    may_be_empty: frozenset[str] = frozenset(),
) -> pl.DataFrame:
    """The `dtypes` columns of a CSV file, plus any `later_dtypes` columns, which are null when the file lacks them.

    Raises
    ------
    ValueError
        If a `dtypes` column is missing, a cell doesn't parse as its column's type, or a cell outside
        `may_be_empty` is empty. `label` names the file in the message.
    """
    later = dict(later_dtypes or {})
    try:
        table = pl.read_csv(text.encode("utf-8"), schema_overrides={**dtypes, **later}, infer_schema=False)
    except pl.exceptions.ComputeError as exc:
        raise ValueError(f"{label}: {exc}") from exc
    missing = [column for column in dtypes if column not in table.columns]
    if missing:
        raise ValueError(f"{label}: missing columns {missing}")
    empty = [column for column in dtypes if column not in may_be_empty and table.get_column(column).has_nulls()]
    if empty:
        raise ValueError(f"{label}: empty cells in {empty}")
    absent = [pl.lit(None, dtype).alias(column) for column, dtype in later.items() if column not in table.columns]
    return table.with_columns(absent).select([*dtypes, *later])


def _teams_by_side(played: pl.DataFrame, season: str) -> pl.DataFrame:
    """Each fixture side's team: the opponent named by the rows on the other side."""
    sides = played.select(
        "fixture", pl.col("was_home").not_().alias("was_home"), pl.col("opponent_team").alias("team_id")
    ).unique()
    all_sides = played.select("fixture", "was_home").unique()
    unknown = all_sides.join(sides, on=["fixture", "was_home"], how="anti")
    ambiguous = sides.filter(pl.struct("fixture", "was_home").is_duplicated())
    if not unknown.is_empty() or not ambiguous.is_empty():
        fixtures = sorted(set(unknown.get_column("fixture")) | set(ambiguous.get_column("fixture")))
        raise ValueError(f"{season}: cannot tell whose side fixtures {fixtures} rows are on")
    return sides


def _positions(players: pl.DataFrame, season: str) -> pl.DataFrame:
    """Each player's code, name and position. Assistant managers get a null position."""
    unknown = players.filter(~pl.col("element_type").is_in([*_POSITIONS, _ASSISTANT_MANAGER]))
    if not unknown.is_empty():
        player = unknown.row(0, named=True)
        raise ValueError(f"{season}: unknown element_type {player['element_type']} for player {player['id']}")
    return players.select(
        pl.col("id").alias("element"),
        "code",
        "web_name",
        pl.col("element_type").replace_strict(_POSITIONS, default=None, return_dtype=pl.String).alias("position"),
    )


def _team_names(history_dir: Path, season: str) -> pl.DataFrame:
    teams_file = history_dir / season / "teams.csv"
    if teams_file.exists():
        teams = _read_csv(teams_file.read_text(encoding="utf-8"), label=f"{season}/teams.csv", dtypes=_TEAM_DTYPES)
        return teams.select(pl.col("id").alias("team_id"), pl.col("name").alias("team_name"))
    team_list = _read_csv(
        (history_dir / "master_team_list.csv").read_text(encoding="utf-8"),
        label="master_team_list.csv",
        dtypes=_TEAM_LIST_DTYPES,
    )
    return team_list.filter(pl.col("season") == season).select(pl.col("team").alias("team_id"), "team_name")


def _with_season(fixtures: pl.DataFrame, season: str) -> pl.DataFrame:
    """Rename the columns to gaffer's names and add the season-level ones."""
    interrupted = season == _INTERRUPTED_SEASON
    gameweek = pl.col("gw")
    if interrupted:
        gameweek = pl.when(gameweek > _LAST_GAMEWEEK).then(gameweek - _RESTART_GAMEWEEK_OFFSET).otherwise(gameweek)
    return fixtures.with_columns(
        pl.lit(season).alias("season"),
        gameweek.alias("gameweek"),
        pl.lit(interrupted).alias("interrupted_season"),
        (pl.col("value") / _PRICE_UNITS_PER_MILLION).alias("price"),
    ).rename(
        {
            "fixture": "fixture_id",
            "opponent_team": "opponent_id",
            "was_home": "is_home",
            "expected_goals": "opta_xg",
            "expected_assists": "opta_xa",
            "expected_goal_involvements": "opta_xgi",
            "expected_goals_conceded": "opta_xgc",
            "defensive_contribution": "defcon",
        }
    )
