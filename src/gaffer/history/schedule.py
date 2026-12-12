"""Builds the schedule, one row per player per fixture, and the fixture counts predictors are given.

The played schedule is the fixtures as they were finally played (vaastav, plus the live season's
checked gameweeks). The live schedule is the fixtures still to be checked, as the snapshot has them
scheduled, for each player's current team.
"""

from pathlib import Path

import polars as pl
from pydantic import TypeAdapter

from gaffer import storage
from gaffer.config import FPL_HISTORY_DIR, RAW_DIR
from gaffer.history.fixtures import ASSISTANT_MANAGER
from gaffer.history.gameweeks import TARGET_HORIZONS
from gaffer.history.live import LiveBootstrap, LiveFixture, load_combined_player_fixtures, load_live_season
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
    }
)
SCHEDULE_SCHEMA = list(_SCHEDULE_DTYPES)

_fixtures = TypeAdapter(list[LiveFixture])


def load_played_schedule(
    history_dir: Path = FPL_HISTORY_DIR, seasons: tuple[str, ...] = SEASONS, *, live_raw_dir: Path | None = None
) -> pl.DataFrame:
    """Every player's fixtures as they were played, for `seasons` (see `load_combined_player_fixtures`)."""
    return load_combined_player_fixtures(history_dir, seasons, live_raw_dir=live_raw_dir).select(SCHEDULE_SCHEMA)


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
            (fixture.event, fixture.id, fixture.kickoff_time, team, opponent, team == fixture.team_h)
            for fixture in fixtures
            for team, opponent in ((fixture.team_h, fixture.team_a), (fixture.team_a, fixture.team_h))
        ],
        schema={
            "gameweek": pl.Int64(),
            "fixture_id": pl.Int64(),
            "kickoff_time": pl.Datetime("us", "UTC"),
            "team_id": pl.Int64(),
            "opponent_id": pl.Int64(),
            "is_home": pl.Boolean(),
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


def count_upcoming_fixtures(schedule: pl.DataFrame, players: pl.DataFrame) -> pl.DataFrame:
    """`fixtures_next_n` for each of `players` (season, gameweek t, code): their fixtures in gameweeks t to t + n - 1.

    A gameweek without a fixture counts 0, and a double counts 2. A count is null when its window
    runs past the season's last scheduled gameweek, since the schedule can't say what's beyond it.
    """
    per_gameweek = schedule.group_by("season", "code", pl.col("gameweek").alias("target")).agg(
        pl.len().cast(pl.Int64).alias("fixtures")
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
            pl.col("fixtures").filter(pl.col("offset") < horizon).sum().alias(f"fixtures_next_{horizon}")
            for horizon in TARGET_HORIZONS
        )
        .join(last_gameweek, on="season", how="left")
    )
    return counts.select(
        *keys,
        *(
            pl.when(pl.col("gameweek") + horizon - 1 <= pl.col("last_gameweek"))
            .then(pl.col(f"fixtures_next_{horizon}"))
            .alias(f"fixtures_next_{horizon}")
            for horizon in TARGET_HORIZONS
        ),
    )
