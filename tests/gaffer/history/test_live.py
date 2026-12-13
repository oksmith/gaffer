import logging
from pathlib import Path

import polars as pl
import pytest

from gaffer import storage
from gaffer.history import fixtures, live, players
from support.live_files import arsenal_v_burnley, history_row, write_snapshot
from support.vaastav_files import match, write_season


def test_the_live_table_has_the_same_schema_as_vaastavs(tmp_path: Path) -> None:
    write_snapshot(tmp_path / "raw", arsenal_v_burnley(1, 1))
    write_season(tmp_path / "history", "2026-27", match(1, 1, home=(1, 10), away=(2, 20)))

    live_table = live.load_live_player_fixtures(tmp_path / "raw")

    assert live_table.schema == fixtures.load_player_fixtures(tmp_path / "history", seasons=("2026-27",)).schema


def test_players_teams_and_positions_come_from_the_bootstrap(tmp_path: Path) -> None:
    write_snapshot(tmp_path, arsenal_v_burnley(1, 1), element_types={10: 1, 20: 4})

    table = live.load_live_player_fixtures(tmp_path).sort("element")

    assert table.select("code", "web_name", "position", "team_name", "opponent_name").rows() == [
        (1010, "Web 10", "GK", "Arsenal", "Burnley"),
        (1020, "Web 20", "FWD", "Burnley", "Arsenal"),
    ]


def test_decimal_stats_sent_as_strings_are_parsed(tmp_path: Path) -> None:
    write_snapshot(tmp_path, arsenal_v_burnley(1, 1, expected_goals="0.31", influence="12.4"))

    table = live.load_live_player_fixtures(tmp_path)

    assert table.select("opta_xg", "influence").unique().rows() == [(0.31, 12.4)]


def test_the_season_comes_from_the_first_deadline(tmp_path: Path) -> None:
    write_snapshot(tmp_path, arsenal_v_burnley(1, 1), first_deadline="2025-08-15T17:30:00Z")

    assert live.load_live_player_fixtures(tmp_path).get_column("season").unique().to_list() == ["2025-26"]


def test_an_unknown_season_raises(tmp_path: Path) -> None:
    write_snapshot(tmp_path, arsenal_v_burnley(1, 1), first_deadline="2014-08-16T10:00:00Z")

    with pytest.raises(ValueError, match="unknown season '2014-15'"):
        live.load_live_player_fixtures(tmp_path)


def test_gameweeks_fpl_has_not_finished_checking_are_dropped(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    write_snapshot(
        tmp_path, arsenal_v_burnley(1, 1) + arsenal_v_burnley(2, 2) + arsenal_v_burnley(3, 3), checked_gameweeks=(1, 2)
    )

    with caplog.at_level(logging.INFO, logger=live.__name__):
        table = live.load_live_player_fixtures(tmp_path)

    assert table.get_column("gameweek").unique().sort().to_list() == [1, 2]
    assert caplog.messages == ["dropped 2 rows from gameweeks FPL hasn't finished checking: [3]"]


def test_before_any_gameweek_is_checked_the_table_is_empty(tmp_path: Path) -> None:
    write_snapshot(tmp_path, arsenal_v_burnley(1, 1), checked_gameweeks=())

    table = live.load_live_player_fixtures(tmp_path)

    assert table.is_empty()
    assert table.columns == fixtures.PLAYER_FIXTURES_SCHEMA


def test_the_shared_rules_apply_to_the_live_season(tmp_path: Path) -> None:
    rows = arsenal_v_burnley(1, 1)
    write_snapshot(tmp_path, rows + rows[:1], element_types={20: 5})

    table = live.load_live_player_fixtures(tmp_path)

    assert table.get_column("element").to_list() == [10]


def test_a_history_row_for_a_player_missing_from_the_bootstrap_raises(tmp_path: Path) -> None:
    write_snapshot(tmp_path, arsenal_v_burnley(1, 1))
    summaries = storage.load_raw("element_summaries", tmp_path)
    assert isinstance(summaries, dict)
    summaries["30"] = {"history": [history_row(30, fixture=1, gameweek=1, opponent=2, home=True)]}
    storage.save_raw("element_summaries", summaries, tmp_path)

    with pytest.raises(ValueError, match=r"2026-27: no player record for elements \[30\]"):
        live.load_live_player_fixtures(tmp_path)


def test_a_bad_stat_raises(tmp_path: Path) -> None:
    write_snapshot(tmp_path, arsenal_v_burnley(1, 1, minutes="ninety"))

    with pytest.raises(ValueError, match="minutes"):
        live.load_live_player_fixtures(tmp_path)


def test_the_live_table_matches_what_vaastav_builds_from_the_same_rows(tmp_path: Path) -> None:
    write_snapshot(tmp_path / "raw", arsenal_v_burnley(1, 1, total_points=6, minutes=90))
    write_season(tmp_path / "history", "2026-27", match(1, 1, home=(1, 10), away=(2, 20), total_points=6, minutes=90))

    live_table = live.load_live_player_fixtures(tmp_path / "raw").sort("element")
    vaastav_table = fixtures.load_player_fixtures(tmp_path / "history", seasons=("2026-27",)).sort("element")

    shared = ["season", "gameweek", "fixture_id", "code", "team_name", "opponent_name", "minutes", "total_points"]
    assert live_table.select(shared).equals(vaastav_table.select(shared))


def test_live_players_come_from_the_bootstrap_in_the_same_schema_as_vaastavs(tmp_path: Path) -> None:
    names = {10: ("David", "Raya Martín", "Raya")}
    write_snapshot(tmp_path / "raw", arsenal_v_burnley(1, 1), element_types={10: 1, 30: 5}, names=names)
    write_season(tmp_path / "history", "2026-27", match(1, 1, home=(1, 10), away=(2, 20)))

    live_players = live.load_live_player_seasons(tmp_path / "raw").sort("element")

    assert live_players.schema == players.load_player_seasons(tmp_path / "history", seasons=("2026-27",)).schema
    assert live_players.rows() == [
        ("2026-27", 1010, 10, "David", "Raya Martín", "Raya", "GK"),
        ("2026-27", 1020, 20, "First 20", "Second 20", "Web 20", "MID"),
    ]


def test_combined_players_take_the_live_season_from_the_snapshot(tmp_path: Path) -> None:
    write_snapshot(tmp_path / "raw", arsenal_v_burnley(1, 1), names={10: ("Live", "Name", "Live")})
    for season in ("2025-26", "2026-27"):
        write_season(tmp_path / "history", season, match(1, 1, home=(1, 10), away=(2, 20)))

    table = live.load_combined_player_seasons(
        tmp_path / "history", seasons=("2025-26", "2026-27"), live_raw_dir=tmp_path / "raw"
    ).filter(pl.col("element") == 10)

    assert table.select("season", "first_name").sort("season").rows() == [("2025-26", "First 10"), ("2026-27", "Live")]


def test_combined_players_without_a_snapshot_come_from_vaastav(tmp_path: Path) -> None:
    write_season(tmp_path, "2026-27", match(1, 1, home=(1, 10), away=(2, 20)))

    table = live.load_combined_player_seasons(tmp_path, seasons=("2026-27",))

    assert table.equals(players.load_player_seasons(tmp_path, seasons=("2026-27",)))
