from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest

from gaffer.history import schedule
from support.live_files import arsenal_v_burnley, fixture, write_snapshot
from support.vaastav_files import match, write_season

_LIVE = "2026-27"


def _rows(table: pl.DataFrame) -> list[tuple]:
    return (
        table.sort("gameweek", "fixture_id", "code")
        .select("gameweek", "fixture_id", "code", "opponent_name", "is_home")
        .rows()
    )


def test_the_played_schedule_has_a_row_per_player_per_fixture_played(tmp_path: Path) -> None:
    write_season(
        tmp_path,
        "2025-26",
        match(1, 1, home=(1, 10), away=(2, 20)) + match(2, 2, home=(3, 30), away=(1, 10)),
    )

    played = schedule.load_played_schedule(tmp_path, ("2025-26",))

    assert played.columns == schedule.SCHEDULE_SCHEMA
    assert _rows(played) == [
        (1, 1, 1010, "Burnley", True),
        (1, 1, 1020, "Arsenal", False),
        (2, 2, 1010, "Chelsea", False),
        (2, 2, 1030, "Arsenal", True),
    ]


def test_the_played_schedule_takes_the_live_season_from_the_snapshot_when_given_one(tmp_path: Path) -> None:
    write_season(tmp_path / "history", "2025-26", match(1, 1, home=(1, 10), away=(2, 20)))
    write_snapshot(tmp_path / "raw", arsenal_v_burnley(7, 2))

    played = schedule.load_played_schedule(tmp_path / "history", ("2025-26", _LIVE), live_raw_dir=tmp_path / "raw")

    assert played.select("season", "fixture_id").unique().sort("season").rows() == [("2025-26", 1), (_LIVE, 7)]


def _live_snapshot(
    raw_dir: Path,
    fixtures: list[dict],
    *,
    element_types: dict[int, int] | None = None,
    element_teams: dict[int, int] | None = None,
) -> None:
    """A snapshot with gameweeks 1 to 3 checked and 4 and 5 to come, and players 10 (Arsenal) and 20 (Burnley)."""
    write_snapshot(
        raw_dir,
        [],
        gameweeks=(1, 2, 3, 4, 5),
        checked_gameweeks=(1, 2, 3),
        fixtures=fixtures,
        element_types=element_types,
        element_teams=element_teams or {10: 1, 20: 2},
    )


def test_the_live_schedule_has_a_row_per_player_per_fixture_not_yet_checked(tmp_path: Path) -> None:
    _live_snapshot(
        tmp_path,
        [fixture(3, 3, home=1, away=2), fixture(4, 4, home=1, away=2), fixture(5, 5, home=2, away=1)],
    )

    live = schedule.load_live_schedule(tmp_path)

    assert live.columns == schedule.SCHEDULE_SCHEMA
    assert live.get_column("season").unique().to_list() == [_LIVE]
    assert live.get_column("kickoff_time").unique().to_list() == [datetime(2026, 9, 20, 14, tzinfo=UTC)]
    assert _rows(live) == [
        (4, 4, 1010, "Burnley", True),
        (4, 4, 1020, "Arsenal", False),
        (5, 5, 1010, "Burnley", False),
        (5, 5, 1020, "Arsenal", True),
    ]


def test_the_live_schedule_follows_each_players_current_team(tmp_path: Path) -> None:
    _live_snapshot(tmp_path, [fixture(4, 4, home=1, away=2)], element_teams={10: 2, 20: 2})

    assert _rows(schedule.load_live_schedule(tmp_path)) == [
        (4, 4, 1010, "Arsenal", False),
        (4, 4, 1020, "Arsenal", False),
    ]


def test_the_live_schedule_leaves_out_fixtures_without_a_gameweek(tmp_path: Path) -> None:
    _live_snapshot(tmp_path, [fixture(4, 4, home=1, away=2), fixture(9, None, home=2, away=1)])

    assert schedule.load_live_schedule(tmp_path).get_column("fixture_id").unique().to_list() == [4]


def test_the_live_schedule_leaves_out_assistant_managers(tmp_path: Path) -> None:
    _live_snapshot(tmp_path, [fixture(4, 4, home=1, away=2)], element_types={10: 3, 20: 3, 30: 5})

    assert sorted(schedule.load_live_schedule(tmp_path).get_column("code").to_list()) == [1010, 1020]


def _schedule(*rows: tuple[str, int, int]) -> pl.DataFrame:
    """A schedule with only the columns the counts read: (season, gameweek, code) per fixture."""
    return pl.DataFrame(rows, schema=["season", "gameweek", "code"], orient="row").with_row_index("fixture_id")


def _players(*rows: tuple[str, int, int]) -> pl.DataFrame:
    """Players to count fixtures for: (season, gameweek t, code)."""
    return pl.DataFrame(rows, schema=["season", "gameweek", "code"], orient="row")


def _counts(table: pl.DataFrame) -> list[tuple]:
    return (
        table.sort("season", "gameweek", "code")
        .select("season", "gameweek", "code", "fixtures_next_1", "fixtures_next_3", "fixtures_next_5")
        .rows()
    )


def test_counts_cover_the_gameweeks_from_t_with_doubles_and_blanks() -> None:
    # Player 1 plays once in GW1, blanks in GW2, has a double in GW3, then plays GW4 to GW6.
    fixtures = _schedule(
        ("2025-26", 1, 1), ("2025-26", 3, 1), ("2025-26", 3, 1), ("2025-26", 4, 1), ("2025-26", 5, 1), ("2025-26", 6, 1)
    )

    counts = schedule.count_upcoming_fixtures(fixtures, _players(("2025-26", 1, 1), ("2025-26", 2, 1)))

    assert counts.columns == ["season", "gameweek", "code", "fixtures_next_1", "fixtures_next_3", "fixtures_next_5"]
    assert _counts(counts) == [("2025-26", 1, 1, 1, 3, 5), ("2025-26", 2, 1, 0, 3, 5)]


def test_a_window_running_past_the_last_scheduled_gameweek_is_null() -> None:
    fixtures = _schedule(("2025-26", 1, 1), ("2025-26", 2, 1), ("2025-26", 3, 1))

    counts = schedule.count_upcoming_fixtures(fixtures, _players(("2025-26", 1, 1), ("2025-26", 3, 1)))

    assert _counts(counts) == [("2025-26", 1, 1, 1, 3, None), ("2025-26", 3, 1, 1, None, None)]


def test_a_player_with_no_fixtures_in_the_window_counts_zero() -> None:
    fixtures = _schedule(*(("2025-26", gameweek, 1) for gameweek in range(1, 8)))

    counts = schedule.count_upcoming_fixtures(fixtures, _players(("2025-26", 1, 2)))

    assert _counts(counts) == [("2025-26", 1, 2, 0, 0, 0)]


def test_counts_keep_seasons_apart() -> None:
    fixtures = _schedule(
        *(("2024-25", gameweek, 1) for gameweek in range(1, 39)), *(("2025-26", gameweek, 1) for gameweek in (1, 2))
    )

    counts = schedule.count_upcoming_fixtures(fixtures, _players(("2024-25", 38, 1)))

    assert _counts(counts) == [("2024-25", 38, 1, 1, None, None)]


def test_counts_keep_every_player_asked_for_and_no_others() -> None:
    fixtures = _schedule(*(("2025-26", gameweek, code) for gameweek in range(1, 8) for code in (1, 2, 3)))

    counts = schedule.count_upcoming_fixtures(fixtures, _players(("2025-26", 2, 1), ("2025-26", 4, 3)))

    assert counts.select("gameweek", "code").rows() == [(2, 1), (4, 3)]


@pytest.mark.parametrize("missing", ["season", "gameweek", "code"])
def test_players_missing_a_key_raise(missing: str) -> None:
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        schedule.count_upcoming_fixtures(_schedule(("2025-26", 1, 1)), _players(("2025-26", 1, 1)).drop(missing))
