"""Builds the schedule, one row per player per fixture, and the summaries of upcoming fixtures predictors are given.

The played schedule is the fixtures as they were finally played (vaastav, plus the live season's
checked gameweeks). The live schedule is the fixtures still to be checked, as the snapshot has them
scheduled, for each player's current team.
"""

from pathlib import Path

import polars as pl
from pydantic import TypeAdapter

from gaffer import storage
from gaffer.config import FPL_HISTORY_DIR, RAW_DIR
from gaffer.history.files import read_csv
from gaffer.history.gameweeks import TARGET_HORIZONS
from gaffer.history.live import LiveBootstrap, LiveFixture, load_combined_player_fixtures, load_live_season
from gaffer.history.players import ASSISTANT_MANAGER
from gaffer.history.vaastav import SEASONS

_SCHEDULE_DTYPES = pl.Schema(
    {
        "season": pl.String(),
        "gameweek": pl.Int64(),
        "fixture_id": pl.Int64(),
        "kickoff_time": pl.Datetime("us", "UTC"),
        "code": pl.Int64(),
        "opponent_id": pl.Int64(),
        "opponent_name": pl.String(),
        "is_home": pl.Boolean(),
        "difficulty": pl.Int64(),
    }
)
SCHEDULE_SCHEMA = list(_SCHEDULE_DTYPES)

_fixtures = TypeAdapter(list[LiveFixture])
# FPL's difficulty ratings start in 2018-19; vaastav has no fixtures.csv before it.
_FIRST_RATED_SEASON = "2018-19"
_RATING_DTYPES: dict[str, pl.DataType] = {
    "id": pl.Int64(),
    "team_h_difficulty": pl.Int64(),
    "team_a_difficulty": pl.Int64(),
}


def load_played_schedule(
    history_dir: Path = FPL_HISTORY_DIR, seasons: tuple[str, ...] = SEASONS, *, live_raw_dir: Path | None = None
) -> pl.DataFrame:
    """Every player's fixtures as they were played, for `seasons` (see `load_combined_player_fixtures`).

    Each fixture's difficulty is FPL's rating for the player's side. It's null before 2018-19, and
    comes from vaastav's fixtures.csv, or the snapshot's fixtures for the live season. vaastav saved
    each season's ratings once, so a rating FPL changed during the season shows its final value.

    Raises
    ------
    ValueError
        If a played fixture in a rated season has no rating.
    """
    fixtures = load_combined_player_fixtures(history_dir, seasons, live_raw_dir=live_raw_dir)
    live_season = None if live_raw_dir is None else load_live_season(live_raw_dir)
    ratings = [
        _sides(_vaastav_ratings(history_dir, season), season)
        for season in seasons
        if season >= _FIRST_RATED_SEASON and season != live_season
    ]
    if live_raw_dir is not None and live_season in seasons:
        live_fixtures = _fixtures.validate_python(storage.load_raw("fixtures", live_raw_dir))
        live_ratings = pl.DataFrame(
            [fixture.model_dump(include=set(_RATING_DTYPES)) for fixture in live_fixtures], schema=_RATING_DTYPES
        )
        ratings.append(_sides(live_ratings, live_season))

    rated = fixtures.join(
        pl.concat(ratings) if ratings else _sides(pl.DataFrame(schema=_RATING_DTYPES), ""),
        on=["season", "fixture_id", "is_home"],
        how="left",
    )
    unrated = rated.filter(pl.col("season") >= _FIRST_RATED_SEASON, pl.col("difficulty").is_null())
    for season in sorted(set(unrated.get_column("season"))):
        fixture_ids = sorted(set(unrated.filter(pl.col("season") == season).get_column("fixture_id")))
        raise ValueError(f"{season}: no difficulty rating for fixtures {fixture_ids}")
    return rated.select(SCHEDULE_SCHEMA)


def _vaastav_ratings(history_dir: Path, season: str) -> pl.DataFrame:
    path = history_dir / season / "fixtures.csv"
    return read_csv(path.read_text(encoding="utf-8"), label=f"{season}/fixtures.csv", dtypes=_RATING_DTYPES)


def _sides(ratings: pl.DataFrame, season: str) -> pl.DataFrame:
    """A row per side of each rated fixture: season, fixture_id, is_home and that side's difficulty."""
    return pl.concat(
        [
            ratings.select(
                pl.lit(season).alias("season"),
                pl.col("id").alias("fixture_id"),
                pl.lit(is_home).alias("is_home"),
                pl.col(column).alias("difficulty"),
            )
            for is_home, column in ((True, "team_h_difficulty"), (False, "team_a_difficulty"))
        ]
    )


def load_live_schedule(raw_dir: Path = RAW_DIR) -> pl.DataFrame:
    """Every player's fixtures in the gameweeks FPL hasn't finished checking, as the snapshot schedules them.

    Players are at their current team, and assistant managers are left out. A postponed fixture
    with no gameweek yet is left out, since it can't count towards any gameweek.
    """
    bootstrap = LiveBootstrap.model_validate(storage.load_raw("bootstrap", raw_dir))
    checked = {gameweek.id for gameweek in bootstrap.events if gameweek.data_checked}
    fixtures = [
        fixture
        for fixture in _fixtures.validate_python(storage.load_raw("fixtures", raw_dir))
        if fixture.event is not None and fixture.event not in checked
    ]
    sides = pl.DataFrame(
        [
            (fixture.event, fixture.id, fixture.kickoff_time, team, opponent, is_home, difficulty)
            for fixture in fixtures
            for team, opponent, is_home, difficulty in (
                (fixture.team_h, fixture.team_a, True, fixture.team_h_difficulty),
                (fixture.team_a, fixture.team_h, False, fixture.team_a_difficulty),
            )
        ],
        schema={
            "gameweek": pl.Int64(),
            "fixture_id": pl.Int64(),
            "kickoff_time": pl.Datetime("us", "UTC"),
            "team_id": pl.Int64(),
            "opponent_id": pl.Int64(),
            "is_home": pl.Boolean(),
            "difficulty": pl.Int64(),
        },
        orient="row",
    )
    players = pl.DataFrame(
        [(player.code, player.team) for player in bootstrap.elements if player.element_type != ASSISTANT_MANAGER],
        schema={"code": pl.Int64(), "team_id": pl.Int64()},
        orient="row",
    )
    team_names = pl.DataFrame(
        [(team.id, team.name) for team in bootstrap.teams],
        schema={"opponent_id": pl.Int64(), "opponent_name": pl.String()},
        orient="row",
    )
    return (
        players.join(sides, on="team_id")
        .join(team_names, on="opponent_id", how="left")
        .with_columns(pl.lit(load_live_season(raw_dir)).alias("season"))
        .select(SCHEDULE_SCHEMA)
    )


def summarise_upcoming_fixtures(schedule: pl.DataFrame, players: pl.DataFrame) -> pl.DataFrame:
    """For each of `players` (season, gameweek t, code), their fixtures in gameweeks t to t + n - 1.

    - `fixtures_next_n` counts them: a gameweek without a fixture counts 0, and a double counts 2.
    - `difficulty_next_n` is their average difficulty, so both of a double count. It's null when
      the window has no rated fixtures.

    Both are null when the window runs past the season's last scheduled gameweek, since the
    schedule can't say what's beyond it.
    """
    per_gameweek = schedule.group_by("season", "code", pl.col("gameweek").alias("target")).agg(
        pl.len().cast(pl.Int64).alias("fixtures"),
        pl.col("difficulty").sum().alias("difficulty_sum"),
        pl.col("difficulty").count().alias("rated"),
    )
    last_gameweek = schedule.group_by("season").agg(pl.col("gameweek").max().alias("last_gameweek"))
    keys = ["season", "gameweek", "code"]
    counts = (
        players.select(keys)
        .with_columns(pl.lit(list(range(max(TARGET_HORIZONS)))).alias("offset"))
        .explode("offset")
        .with_columns((pl.col("gameweek") + pl.col("offset")).alias("target"))
        .join(per_gameweek, on=["season", "code", "target"], how="left")
        .group_by(keys, maintain_order=True)
        .agg(
            *(
                pl.col("fixtures").filter(pl.col("offset") < horizon).sum().alias(f"fixtures_next_{horizon}")
                for horizon in TARGET_HORIZONS
            ),
            *(
                (
                    pl.col("difficulty_sum").filter(pl.col("offset") < horizon).sum()
                    / pl.col("rated").filter(pl.col("offset") < horizon).sum()
                ).alias(f"difficulty_next_{horizon}")
                for horizon in TARGET_HORIZONS
            ),
        )
        .join(last_gameweek, on="season", how="left")
    )
    return counts.select(
        *keys,
        *(
            pl.when(pl.col("gameweek") + horizon - 1 <= pl.col("last_gameweek"))
            .then(pl.col(f"{summary}_next_{horizon}").fill_nan(None))
            .alias(f"{summary}_next_{horizon}")
            for summary in ("fixtures", "difficulty")
            for horizon in TARGET_HORIZONS
        ),
    )
