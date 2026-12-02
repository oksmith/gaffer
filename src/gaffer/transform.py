from datetime import datetime
from pathlib import Path

import polars as pl
from pydantic import BaseModel, TypeAdapter

from gaffer import storage
from gaffer.config import RAW_DIR

_STAT_DECIMALS = 4
_FULL_APPEARANCE_MINUTES = 60  # FPL awards its full appearance points from 60 minutes

PLAYERS_SCHEMA = [
    "id",
    "name",
    "team_id",
    "team_name",
    "team_short",
    "position",
    "status",
    "price",
    "minutes",
    "total_points",
    "goals_scored",
    "assists",
    "expected_goals",
    "expected_assists",
    "expected_goal_involvements",
    "defcon",
    "xg_per_90",
    "xa_per_90",
    "xgi_per_90",
    "defcon_per_90",
]

PLAYER_HISTORY_SCHEMA = [
    "player_id",
    "fixture_id",
    "gameweek",
    "kickoff_time",
    "minutes",
    "starts",
    "total_points",
    "goals_scored",
    "assists",
    "expected_goals",
    "expected_assists",
    "expected_goal_involvements",
    "defcon",
]

FORM_SCHEMA = [
    "player_id",
    "form_fixtures",
    "form_minutes",
    "form_starts",
    "form_60_plus",
    "form_points",
    "form_xg_per_90",
    "form_xa_per_90",
    "form_xgi_per_90",
    "form_defcon_per_90",
]

TEAM_FIXTURES_SCHEMA = [
    "team_id",
    "gameweek",
    "opponent_id",
    "opponent_short",
    "is_home",
    "difficulty",
    "finished",
]


class Team(BaseModel, frozen=True, extra="ignore"):
    """The fields we read off each bootstrap-static team."""

    id: int
    name: str
    short_name: str


class ElementType(BaseModel, frozen=True, extra="ignore"):
    """The fields we read off each bootstrap-static element type."""

    id: int
    singular_name: str


class Element(BaseModel, frozen=True, extra="ignore"):
    """The fields we read off each bootstrap-static element (player)."""

    id: int
    web_name: str
    team: int
    element_type: int
    status: str
    now_cost: int
    minutes: int
    total_points: int
    goals_scored: int
    assists: int
    expected_goals: float
    expected_assists: float
    expected_goal_involvements: float
    defensive_contribution: int


class Bootstrap(BaseModel, frozen=True, extra="ignore"):
    """Envelope for the bootstrap-static fields `build_players` reads."""

    elements: list[Element]
    teams: list[Team]
    element_types: list[ElementType]


class Fixture(BaseModel, frozen=True, extra="ignore"):
    """The fields we read off each fixture."""

    event: int | None
    team_h: int
    team_a: int
    team_h_difficulty: int
    team_a_difficulty: int
    finished: bool


class PlayerFixtureStats(BaseModel, frozen=True, extra="ignore"):
    """The fields we read off each entry in an element-summary's history."""

    element: int
    fixture: int
    round: int
    kickoff_time: datetime
    minutes: int
    starts: int
    total_points: int
    goals_scored: int
    assists: int
    expected_goals: float
    expected_assists: float
    expected_goal_involvements: float
    defensive_contribution: int


class ElementSummary(BaseModel, frozen=True, extra="ignore"):
    """Envelope for the element-summary fields `build_player_history` reads."""

    history: list[PlayerFixtureStats]


_fixtures_adapter = TypeAdapter(list[Fixture])
_element_summaries_adapter = TypeAdapter(dict[int, ElementSummary])

_PLAYER_FIXTURE_STATS_DTYPES: dict[str, pl.DataType] = {
    "element": pl.Int64(),
    "fixture": pl.Int64(),
    "round": pl.Int64(),
    "kickoff_time": pl.Datetime("us", "UTC"),
    "minutes": pl.Int64(),
    "starts": pl.Int64(),
    "total_points": pl.Int64(),
    "goals_scored": pl.Int64(),
    "assists": pl.Int64(),
    "expected_goals": pl.Float64(),
    "expected_assists": pl.Float64(),
    "expected_goal_involvements": pl.Float64(),
    "defensive_contribution": pl.Int64(),
}


def _per_90(stat: pl.Expr, minutes: pl.Expr) -> pl.Expr:
    return pl.when(minutes == 0).then(None).otherwise(stat / (minutes / 90))


def build_players(bootstrap: Bootstrap) -> pl.DataFrame:
    """One row per player: season-to-date totals, guarded per-90s, joined labels."""
    teams = pl.DataFrame([t.model_dump() for t in bootstrap.teams]).select(
        pl.col("id").alias("team_id"),
        pl.col("name").alias("team_name"),
        pl.col("short_name").alias("team_short"),
    )
    element_types = pl.DataFrame([et.model_dump() for et in bootstrap.element_types]).select(
        pl.col("id").alias("element_type"),
        pl.col("singular_name").alias("position"),
    )

    players = (
        pl.DataFrame([e.model_dump() for e in bootstrap.elements])
        .rename({"web_name": "name", "team": "team_id", "defensive_contribution": "defcon"})
        .with_columns((pl.col("now_cost") / 10).round(1).alias("price"))  # FPL prices are always whole tenths
        .join(teams, on="team_id", how="left")
        .join(element_types, on="element_type", how="left")
        .with_columns(
            _per_90(pl.col("expected_goals"), pl.col("minutes")).alias("xg_per_90"),
            _per_90(pl.col("expected_assists"), pl.col("minutes")).alias("xa_per_90"),
            _per_90(pl.col("expected_goal_involvements"), pl.col("minutes")).alias("xgi_per_90"),
            _per_90(pl.col("defcon"), pl.col("minutes")).alias("defcon_per_90"),
        )
        .with_columns(
            pl.col(
                "expected_goals",
                "expected_assists",
                "expected_goal_involvements",
                "xg_per_90",
                "xa_per_90",
                "xgi_per_90",
                "defcon_per_90",
            ).round(_STAT_DECIMALS)
        )
    )
    return players.select(PLAYERS_SCHEMA)


def build_team_fixtures(fixtures: list[Fixture], teams: list[Team]) -> pl.DataFrame:
    """One row per team per fixture, difficulty always from that team's perspective."""
    fx = pl.DataFrame([f.model_dump() for f in fixtures])
    opponent_names = pl.DataFrame([t.model_dump() for t in teams]).select(
        pl.col("id").alias("opponent_id"),
        pl.col("short_name").alias("opponent_short"),
    )

    # Each raw fixture is one row naming two teams (team_h, team_a).
    # We emit it as two rows (one per team), so "team_id" is always the team _this row is about_
    # and "opponent_id" is always the other one.
    #
    # NOTE: FPL's difficulty fields are already per-team despite the h/a-looking names... team_h_difficulty
    # is the difficulty FOR team_h (not a property of team_a), and team_a_difficulty is the difficulty
    # FOR team_a.
    # So the home row takes team_h_difficulty and the away row takes team_a_difficulty - each team's own
    # column.
    home = fx.select(
        pl.col("team_h").alias("team_id"),
        pl.col("event").alias("gameweek"),
        pl.col("team_a").alias("opponent_id"),
        pl.lit(True).alias("is_home"),
        pl.col("team_h_difficulty").alias("difficulty"),
        pl.col("finished"),
    )
    away = fx.select(
        pl.col("team_a").alias("team_id"),
        pl.col("event").alias("gameweek"),
        pl.col("team_h").alias("opponent_id"),
        pl.lit(False).alias("is_home"),
        pl.col("team_a_difficulty").alias("difficulty"),
        pl.col("finished"),
    )

    return pl.concat([home, away]).join(opponent_names, on="opponent_id", how="left").select(TEAM_FIXTURES_SCHEMA)


def build_player_history(summaries: list[ElementSummary]) -> pl.DataFrame:
    """One row per player per fixture they were registered for, including 0-minute ones."""
    rows = []
    for summary in summaries:
        rows.extend(stats.model_dump() for stats in summary.history)
    history = pl.DataFrame(rows, schema=_PLAYER_FIXTURE_STATS_DTYPES).rename(
        {
            "element": "player_id",
            "fixture": "fixture_id",
            "round": "gameweek",
            "defensive_contribution": "defcon",
        }
    )
    return history.select(PLAYER_HISTORY_SCHEMA)


def build_form(history: pl.DataFrame, last_n: int) -> pl.DataFrame:
    """One row per player: totals and per-90s over that player's last `last_n` fixtures."""
    if last_n < 1:
        raise ValueError(f"last_n must be at least 1, got {last_n}")

    recency = pl.col("kickoff_time").rank("ordinal", descending=True).over("player_id")
    minutes = pl.col("form_minutes")
    form = (
        history.filter(recency <= last_n)
        .group_by("player_id")
        .agg(
            pl.len().alias("form_fixtures"),
            pl.col("minutes").sum().alias("form_minutes"),
            pl.col("starts").sum().alias("form_starts"),
            (pl.col("minutes") >= _FULL_APPEARANCE_MINUTES).sum().alias("form_60_plus"),
            pl.col("total_points").sum().alias("form_points"),
            pl.col("expected_goals").sum(),
            pl.col("expected_assists").sum(),
            pl.col("expected_goal_involvements").sum(),
            pl.col("defcon").sum(),
        )
        .with_columns(
            _per_90(pl.col("expected_goals"), minutes).round(_STAT_DECIMALS).alias("form_xg_per_90"),
            _per_90(pl.col("expected_assists"), minutes).round(_STAT_DECIMALS).alias("form_xa_per_90"),
            _per_90(pl.col("expected_goal_involvements"), minutes).round(_STAT_DECIMALS).alias("form_xgi_per_90"),
            _per_90(pl.col("defcon"), minutes).round(_STAT_DECIMALS).alias("form_defcon_per_90"),
        )
    )
    return form.select(FORM_SCHEMA)


def load_players(raw_dir: Path = RAW_DIR) -> pl.DataFrame:
    raw = storage.load_raw("bootstrap", raw_dir)
    if not isinstance(raw, dict):
        raise TypeError(f"expected a JSON object from bootstrap.json, got {type(raw).__name__}")
    return build_players(Bootstrap.model_validate(raw))


def load_team_fixtures(raw_dir: Path = RAW_DIR) -> pl.DataFrame:
    raw_bootstrap = storage.load_raw("bootstrap", raw_dir)
    raw_fixtures = storage.load_raw("fixtures", raw_dir)
    if not isinstance(raw_bootstrap, dict):
        raise TypeError(f"expected a JSON object from bootstrap.json, got {type(raw_bootstrap).__name__}")
    if not isinstance(raw_fixtures, list):
        raise TypeError(f"expected a JSON array from fixtures.json, got {type(raw_fixtures).__name__}")
    bootstrap = Bootstrap.model_validate(raw_bootstrap)
    fixtures = _fixtures_adapter.validate_python(raw_fixtures)
    return build_team_fixtures(fixtures, bootstrap.teams)


def load_player_history(raw_dir: Path = RAW_DIR) -> pl.DataFrame:
    raw = storage.load_raw("element_summaries", raw_dir)
    if not isinstance(raw, dict):
        raise TypeError(f"expected a JSON object from element_summaries.json, got {type(raw).__name__}")
    summaries = _element_summaries_adapter.validate_python(raw)
    return build_player_history(list(summaries.values()))
