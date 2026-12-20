from collections.abc import Sequence
from pathlib import Path

import polars as pl
import pytest

from gaffer import storage
from gaffer.history import gameweeks
from support.live_files import arsenal_v_burnley, write_snapshot
from support.understat_files import write_understat_table
from support.vaastav_files import match, player_row, write_csv, write_season


def _load_gameweeks(
    history_dir: Path, *seasons: str, understat: Sequence[tuple[str, int, int, float, float]] = ()
) -> pl.DataFrame:
    """The table for `seasons`, with Understat's (season, fixture_id, code, xg, xa) rows."""
    understat_path = write_understat_table(history_dir / "understat.parquet", understat)
    return gameweeks.load_player_gameweeks(history_dir, seasons=seasons, understat_path=understat_path)


def _player(table: pl.DataFrame, element: int) -> pl.DataFrame:
    return table.filter(pl.col("element") == element).sort("gameweek")


def _three_gameweeks_with_a_blank(**stats: object) -> list[dict]:
    """Arsenal (10) play every gameweek, Burnley (20) blank in GW2, and Chelsea (30) join in GW2."""
    return (
        match(1, 1, home=(1, 10), away=(2, 20), **stats)
        + match(2, 2, home=(1, 10), away=(3, 30), **stats)
        + match(3, 3, home=(2, 20), away=(1, 10), **stats)
    )


def test_gameweeks_have_one_row_per_player_per_gameweek(tmp_path: Path) -> None:
    write_season(tmp_path, "2024-25", _three_gameweeks_with_a_blank())

    table = _load_gameweeks(tmp_path, "2024-25")

    assert table.columns == gameweeks.PLAYER_GAMEWEEKS_SCHEMA
    assert table.group_by("code").len().sort("code").rows() == [(1010, 3), (1020, 3), (1030, 2)]


def test_a_double_gameweek_sums_its_fixtures(tmp_path: Path) -> None:
    rows = [
        player_row(10, fixture=1, gameweek=1, opponent=2, home=True, total_points=2, minutes=90, value=55),
        player_row(20, fixture=1, gameweek=1, opponent=1, home=False),
        player_row(30, fixture=2, gameweek=1, opponent=1, home=True),
        player_row(10, fixture=2, gameweek=1, opponent=3, home=False, total_points=9, minutes=85, value=55),
    ]
    write_season(tmp_path, "2024-25", rows)

    gameweek = _player(_load_gameweeks(tmp_path, "2024-25"), 10)

    assert gameweek.select("fixture_count", "total_points", "minutes", "price").rows() == [(2, 11, 175, 5.5)]


def test_a_blank_gameweek_has_no_fixtures_and_no_points(tmp_path: Path) -> None:
    write_season(tmp_path, "2024-25", _three_gameweeks_with_a_blank(total_points=3, minutes=90))

    burnley = _player(_load_gameweeks(tmp_path, "2024-25"), 20)

    assert burnley.select("gameweek", "fixture_count", "total_points", "minutes").rows() == [
        (1, 1, 3, 90),
        (2, 0, 0, 0),
        (3, 1, 3, 90),
    ]


def test_a_blank_gameweek_keeps_the_team_but_has_no_price(tmp_path: Path) -> None:
    write_season(tmp_path, "2024-25", _three_gameweeks_with_a_blank())

    blank = _player(_load_gameweeks(tmp_path, "2024-25"), 20).filter(pl.col("gameweek") == 2)

    assert blank.select("team_name", "position", "price", "selected").row(0) == ("Burnley", "MID", None, None)


def test_a_player_has_no_rows_before_their_first_fixture(tmp_path: Path) -> None:
    write_season(tmp_path, "2024-25", _three_gameweeks_with_a_blank())

    chelsea = _player(_load_gameweeks(tmp_path, "2024-25"), 30)

    assert chelsea.select("gameweek", "fixture_count").rows() == [(2, 1), (3, 0)]


def test_a_gameweek_nobody_played_is_a_blank_for_everyone(tmp_path: Path) -> None:
    rows = match(1, 1, home=(1, 10), away=(2, 20)) + match(2, 3, home=(2, 20), away=(1, 10))
    write_season(tmp_path, "2022-23", rows)

    table = _load_gameweeks(tmp_path, "2022-23").filter(pl.col("gameweek") == 2)

    assert table.select("element", "fixture_count").sort("element").rows() == [(10, 0), (20, 0)]


def test_a_stat_the_season_has_is_zero_on_a_blank(tmp_path: Path) -> None:
    write_season(tmp_path, "2024-25", _three_gameweeks_with_a_blank(expected_goals="0.4"))

    burnley = _player(_load_gameweeks(tmp_path, "2024-25"), 20)

    assert burnley.get_column("opta_xg").to_list() == [0.4, 0.0, 0.4]


def test_a_stat_the_season_lacks_stays_null(tmp_path: Path) -> None:
    write_season(tmp_path, "2021-22", _three_gameweeks_with_a_blank())

    burnley = _player(_load_gameweeks(tmp_path, "2021-22"), 20)

    assert burnley.get_column("opta_xg").to_list() == [None, None, None]


def test_a_blank_before_a_stat_was_published_stays_null(tmp_path: Path) -> None:
    rows = (
        match(1, 14, home=(1, 10), away=(2, 20), expected_goals="0.00000")
        + match(2, 15, home=(1, 10), away=(3, 30), expected_goals="0.00000")
        + match(3, 16, home=(1, 10), away=(3, 30), expected_goals="0.4")
        + match(4, 17, home=(2, 20), away=(1, 10), expected_goals="0.4")
    )
    write_season(tmp_path, "2022-23", rows)

    burnley = _player(_load_gameweeks(tmp_path, "2022-23"), 20)

    assert burnley.select("gameweek", "opta_xg").rows() == [(14, None), (15, None), (16, 0.0), (17, 0.4)]


def _understat(table: pl.DataFrame, element: int) -> list[tuple]:
    return _player(table, element).select("gameweek", "understat_xg", "understat_xa").rows()


def test_understat_stats_join_on_the_fixture_and_sum_over_a_double(tmp_path: Path) -> None:
    rows = match(1, 1, home=(1, 10), away=(2, 20)) + match(2, 1, home=(3, 30), away=(1, 10))
    write_season(tmp_path, "2024-25", rows)
    understat = [("2024-25", 1, 1010, 0.5, 0.25), ("2024-25", 2, 1010, 1.0, 0.5), ("2023-24", 1, 1010, 9.0, 9.0)]

    table = _load_gameweeks(tmp_path, "2024-25", understat=understat)

    assert _understat(table, 10) == [(1, 1.5, 0.75)]


def test_understat_stats_are_zero_for_a_blank_or_a_fixture_understat_has_no_row_for(tmp_path: Path) -> None:
    write_season(tmp_path, "2024-25", _three_gameweeks_with_a_blank())

    table = _load_gameweeks(tmp_path, "2024-25", understat=[("2024-25", 1, 1020, 0.5, 0.25)])

    assert _understat(table, 20) == [(1, 0.5, 0.25), (2, 0.0, 0.0), (3, 0.0, 0.0)]


def test_understat_stats_are_null_in_a_season_understat_does_not_cover(tmp_path: Path) -> None:
    for season in ("2024-25", "2025-26"):
        write_season(tmp_path, season, match(1, 1, home=(1, 10), away=(2, 20)))

    table = _load_gameweeks(tmp_path, "2024-25", "2025-26", understat=[("2024-25", 1, 1020, 0.5, 0.25)])

    by_season = _player(table, 10).sort("season").select("season", "understat_xg", "understat_xa")
    assert by_season.rows() == [("2024-25", 0.0, 0.0), ("2025-26", None, None)]


def test_a_missing_understat_table_raises_with_how_to_build_it(tmp_path: Path) -> None:
    write_season(tmp_path, "2024-25", match(1, 1, home=(1, 10), away=(2, 20)))

    with pytest.raises(FileNotFoundError, match="run `uv run build-understat`"):
        gameweeks.load_player_gameweeks(tmp_path, seasons=("2024-25",), understat_path=tmp_path / "missing.parquet")


def test_the_team_follows_a_player_who_changes_club(tmp_path: Path) -> None:
    rows = (
        match(1, 1, home=(1, 10), away=(2, 20))
        + match(2, 2, home=(3, 10), away=(2, 21))
        + match(3, 3, home=(1, 11), away=(2, 20))
    )
    write_season(tmp_path, "2024-25", rows)

    moved = _player(_load_gameweeks(tmp_path, "2024-25"), 10)

    assert moved.get_column("team_name").to_list() == ["Arsenal", "Chelsea", "Chelsea"]


def test_a_gameweek_with_fixtures_for_two_clubs_takes_the_later_club(tmp_path: Path) -> None:
    rows = match(1, 1, home=(1, 10), away=(2, 20), kickoff_time="2024-08-17T14:00:00Z") + match(
        2, 1, home=(3, 10), away=(2, 21), kickoff_time="2024-08-20T19:00:00Z"
    )
    write_season(tmp_path, "2024-25", rows)

    moved = _player(_load_gameweeks(tmp_path, "2024-25"), 10)

    assert moved.select("fixture_count", "team_name").rows() == [(2, "Chelsea")]


def test_targets_sum_the_points_of_the_next_gameweeks(tmp_path: Path) -> None:
    rows = []
    for gameweek in range(1, 6):
        rows += match(gameweek, gameweek, home=(1, 10), away=(2, 20), total_points=gameweek)
    write_season(tmp_path, "2024-25", rows)

    arsenal = _player(_load_gameweeks(tmp_path, "2024-25"), 10)

    assert arsenal.select("points_next_1", "points_next_3", "points_next_5").rows() == [
        (1, 6, 15),
        (2, 9, None),
        (3, 12, None),
        (4, None, None),
        (5, None, None),
    ]


def test_targets_count_a_blank_as_zero_points(tmp_path: Path) -> None:
    write_season(tmp_path, "2024-25", _three_gameweeks_with_a_blank(total_points=4))

    burnley = _player(_load_gameweeks(tmp_path, "2024-25"), 20)

    assert burnley.get_column("points_next_3").to_list() == [8, None, None]


def test_targets_end_at_each_seasons_own_last_gameweek(tmp_path: Path) -> None:
    write_season(tmp_path, "2025-26", _three_gameweeks_with_a_blank(total_points=1))
    write_season(tmp_path, "2026-27", match(1, 1, home=(1, 10), away=(2, 20), total_points=1))

    table = _load_gameweeks(tmp_path, "2025-26", "2026-27").filter(pl.col("element") == 10)

    assert table.select("season", "gameweek", "points_next_1", "points_next_3").sort("season", "gameweek").rows() == [
        ("2025-26", 1, 1, 3),
        ("2025-26", 2, 1, None),
        ("2025-26", 3, 1, None),
        ("2026-27", 1, 1, None),
    ]


def test_a_season_with_no_gameweeks_yet_gives_no_gameweek_rows(tmp_path: Path) -> None:
    header = ",".join(player_row(1, fixture=1, gameweek=1, opponent=2, home=True))
    storage.save_file(tmp_path / "2026-27" / "gws" / "merged_gw.csv", f"{header}\n".encode())
    write_csv(
        tmp_path / "2026-27" / "players_raw.csv",
        [{"id": 1, "code": 1, "element_type": 1, "first_name": "F", "second_name": "S", "web_name": "A"}],
    )
    write_csv(tmp_path / "2026-27" / "teams.csv", [{"id": 1, "name": "Arsenal"}])

    table = _load_gameweeks(tmp_path, "2026-27")

    assert table.is_empty()
    assert table.columns == gameweeks.PLAYER_GAMEWEEKS_SCHEMA


def _write_both_sources(tmp_path: Path) -> None:
    """vaastav's 2025-26 and 2026-27, with 4 and 1 points per player, and a live 2026-27 snapshot with 9."""
    write_season(tmp_path / "history", "2025-26", match(1, 1, home=(1, 10), away=(2, 20), total_points=4))
    write_season(tmp_path / "history", "2026-27", match(1, 1, home=(1, 10), away=(2, 20), total_points=1))
    write_snapshot(tmp_path / "raw", arsenal_v_burnley(1, 1, total_points=9))


def _points_by_season(table: pl.DataFrame) -> list[tuple[str, list[int]]]:
    return table.group_by("season").agg(pl.col("total_points").sort()).sort("season").rows()


def test_the_live_season_comes_from_the_live_snapshot_when_given_one(tmp_path: Path) -> None:
    _write_both_sources(tmp_path)

    table = gameweeks.load_player_gameweeks(
        tmp_path / "history",
        understat_path=write_understat_table(tmp_path / "understat.parquet"),
        seasons=("2025-26", "2026-27"),
        live_raw_dir=tmp_path / "raw",
    )

    assert _points_by_season(table) == [("2025-26", [4, 4]), ("2026-27", [9, 9])]


def test_without_a_live_snapshot_every_season_comes_from_vaastav(tmp_path: Path) -> None:
    _write_both_sources(tmp_path)

    table = gameweeks.load_player_gameweeks(
        tmp_path / "history",
        understat_path=write_understat_table(tmp_path / "understat.parquet"),
        seasons=("2025-26", "2026-27"),
    )

    assert _points_by_season(table) == [("2025-26", [4, 4]), ("2026-27", [1, 1])]


def test_vaastav_needs_no_copy_of_the_live_season(tmp_path: Path) -> None:
    write_season(tmp_path / "history", "2025-26", match(1, 1, home=(1, 10), away=(2, 20), total_points=4))
    write_snapshot(tmp_path / "raw", arsenal_v_burnley(1, 1, total_points=9))

    table = gameweeks.load_player_gameweeks(
        tmp_path / "history",
        understat_path=write_understat_table(tmp_path / "understat.parquet"),
        seasons=("2025-26", "2026-27"),
        live_raw_dir=tmp_path / "raw",
    )

    assert _points_by_season(table) == [("2025-26", [4, 4]), ("2026-27", [9, 9])]


def test_the_live_snapshot_is_ignored_when_its_season_is_not_asked_for(tmp_path: Path) -> None:
    _write_both_sources(tmp_path)

    table = gameweeks.load_player_gameweeks(
        tmp_path / "history",
        understat_path=write_understat_table(tmp_path / "understat.parquet"),
        seasons=("2025-26",),
        live_raw_dir=tmp_path / "raw",
    )

    assert _points_by_season(table) == [("2025-26", [4, 4])]


def test_only_the_live_season_can_be_asked_for(tmp_path: Path) -> None:
    _write_both_sources(tmp_path)

    table = gameweeks.load_player_gameweeks(
        tmp_path / "history",
        understat_path=write_understat_table(tmp_path / "understat.parquet"),
        seasons=("2026-27",),
        live_raw_dir=tmp_path / "raw",
    )

    assert _points_by_season(table) == [("2026-27", [9, 9])]


def test_asking_for_no_seasons_with_a_live_snapshot_raises(tmp_path: Path) -> None:
    _write_both_sources(tmp_path)

    with pytest.raises(ValueError, match="no seasons given"):
        gameweeks.load_player_gameweeks(
            tmp_path / "history",
            understat_path=write_understat_table(tmp_path / "understat.parquet"),
            seasons=(),
            live_raw_dir=tmp_path / "raw",
        )
