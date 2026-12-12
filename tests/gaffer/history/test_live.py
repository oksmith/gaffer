import logging
from pathlib import Path

import pytest
from vaastav_files import match, write_season

from gaffer import storage
from gaffer.history import fixtures, live

_TEAMS = [{"id": 1, "name": "Arsenal"}, {"id": 2, "name": "Burnley"}]


def _history_row(element: int, *, fixture: int, gameweek: int, opponent: int, home: bool, **stats: object) -> dict:
    """One entry of an element-summary's history, typed as the FPL API sends it (decimals as strings)."""
    row: dict[str, object] = {
        "element": element,
        "fixture": fixture,
        "round": gameweek,
        "kickoff_time": "2026-08-21T19:00:00Z",
        "opponent_team": opponent,
        "was_home": home,
        "team_h_score": 2,
        "team_a_score": 1,
        "value": 55,
        "influence": "0.0",
        "creativity": "0.0",
        "threat": "0.0",
        "ict_index": "0.0",
        "expected_goals": "0.00",
        "expected_assists": "0.00",
        "expected_goal_involvements": "0.00",
        "expected_goals_conceded": "0.00",
    }
    for column in (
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
        "selected",
        "transfers_in",
        "transfers_out",
        "transfers_balance",
        "defensive_contribution",
        "tackles",
        "recoveries",
        "clearances_blocks_interceptions",
    ):
        row[column] = 0
    return row | stats


def _match(fixture: int, gameweek: int, **stats: object) -> list[dict]:
    """Arsenal's player 10 at home to Burnley's player 20."""
    return [
        _history_row(10, fixture=fixture, gameweek=gameweek, opponent=2, home=True, **stats),
        _history_row(20, fixture=fixture, gameweek=gameweek, opponent=1, home=False, **stats),
    ]


def _write_snapshot(
    raw_dir: Path,
    history: list[dict],
    *,
    checked_gameweeks: tuple[int, ...] = (1, 2, 3),
    first_deadline: str = "2026-08-21T17:30:00Z",
    element_types: dict[int, int] | None = None,
) -> None:
    """A bootstrap and element summaries like `fetch-data` saves, for gameweeks 1 to 3."""
    elements = sorted({row["element"] for row in history} | set(element_types or {}))
    types = element_types or {}
    bootstrap = {
        "elements": [
            {"id": e, "code": 1000 + e, "element_type": types.get(e, 3), "web_name": f"Web {e}"} for e in elements
        ],
        "teams": _TEAMS,
        "events": [
            {
                "id": gameweek,
                "deadline_time": first_deadline if gameweek == 1 else "2026-09-01T17:30:00Z",
                "data_checked": gameweek in checked_gameweeks,
            }
            for gameweek in (1, 2, 3)
        ],
    }
    summaries = {e: {"history": [row for row in history if row["element"] == e]} for e in elements}
    storage.save_raw("bootstrap", bootstrap, raw_dir)
    storage.save_raw("element_summaries", summaries, raw_dir)


def test_the_live_table_has_the_same_schema_as_vaastavs(tmp_path: Path) -> None:
    _write_snapshot(tmp_path / "raw", _match(1, 1))
    write_season(tmp_path / "history", "2026-27", match(1, 1, home=(1, 10), away=(2, 20)))

    live_table = live.load_live_player_fixtures(tmp_path / "raw")

    assert live_table.schema == fixtures.load_player_fixtures(tmp_path / "history", seasons=("2026-27",)).schema


def test_players_teams_and_positions_come_from_the_bootstrap(tmp_path: Path) -> None:
    _write_snapshot(tmp_path, _match(1, 1), element_types={10: 1, 20: 4})

    table = live.load_live_player_fixtures(tmp_path).sort("element")

    assert table.select("code", "web_name", "position", "team_name", "opponent_name").rows() == [
        (1010, "Web 10", "GK", "Arsenal", "Burnley"),
        (1020, "Web 20", "FWD", "Burnley", "Arsenal"),
    ]


def test_decimal_stats_sent_as_strings_are_parsed(tmp_path: Path) -> None:
    _write_snapshot(tmp_path, _match(1, 1, expected_goals="0.31", influence="12.4"))

    table = live.load_live_player_fixtures(tmp_path)

    assert table.select("opta_xg", "influence").unique().rows() == [(0.31, 12.4)]


def test_the_season_comes_from_the_first_deadline(tmp_path: Path) -> None:
    _write_snapshot(tmp_path, _match(1, 1), first_deadline="2025-08-15T17:30:00Z")

    assert live.load_live_player_fixtures(tmp_path).get_column("season").unique().to_list() == ["2025-26"]


def test_an_unknown_season_raises(tmp_path: Path) -> None:
    _write_snapshot(tmp_path, _match(1, 1), first_deadline="2014-08-16T10:00:00Z")

    with pytest.raises(ValueError, match="unknown season '2014-15'"):
        live.load_live_player_fixtures(tmp_path)


def test_gameweeks_fpl_has_not_finished_checking_are_dropped(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    _write_snapshot(tmp_path, _match(1, 1) + _match(2, 2) + _match(3, 3), checked_gameweeks=(1, 2))

    with caplog.at_level(logging.INFO, logger=live.__name__):
        table = live.load_live_player_fixtures(tmp_path)

    assert table.get_column("gameweek").unique().sort().to_list() == [1, 2]
    assert caplog.messages == ["dropped 2 rows from gameweeks FPL hasn't finished checking: [3]"]


def test_before_any_gameweek_is_checked_the_table_is_empty(tmp_path: Path) -> None:
    _write_snapshot(tmp_path, _match(1, 1), checked_gameweeks=())

    table = live.load_live_player_fixtures(tmp_path)

    assert table.is_empty()
    assert table.columns == fixtures.PLAYER_FIXTURES_SCHEMA


def test_the_shared_rules_apply_to_the_live_season(tmp_path: Path) -> None:
    rows = _match(1, 1)
    _write_snapshot(tmp_path, rows + rows[:1], element_types={20: 5})

    table = live.load_live_player_fixtures(tmp_path)

    assert table.get_column("element").to_list() == [10]


def test_a_history_row_for_a_player_missing_from_the_bootstrap_raises(tmp_path: Path) -> None:
    _write_snapshot(tmp_path, _match(1, 1))
    summaries = storage.load_raw("element_summaries", tmp_path)
    assert isinstance(summaries, dict)
    summaries["30"] = {"history": [_history_row(30, fixture=1, gameweek=1, opponent=2, home=True)]}
    storage.save_raw("element_summaries", summaries, tmp_path)

    with pytest.raises(ValueError, match=r"2026-27: no player record for elements \[30\]"):
        live.load_live_player_fixtures(tmp_path)


def test_a_bad_stat_raises(tmp_path: Path) -> None:
    _write_snapshot(tmp_path, _match(1, 1, minutes="ninety"))

    with pytest.raises(ValueError, match="minutes"):
        live.load_live_player_fixtures(tmp_path)


def test_the_live_table_matches_what_vaastav_builds_from_the_same_rows(tmp_path: Path) -> None:
    _write_snapshot(tmp_path / "raw", _match(1, 1, total_points=6, minutes=90))
    write_season(tmp_path / "history", "2026-27", match(1, 1, home=(1, 10), away=(2, 20), total_points=6, minutes=90))

    live_table = live.load_live_player_fixtures(tmp_path / "raw").sort("element")
    vaastav_table = fixtures.load_player_fixtures(tmp_path / "history", seasons=("2026-27",)).sort("element")

    shared = ["season", "gameweek", "fixture_id", "code", "team_name", "opponent_name", "minutes", "total_points"]
    assert live_table.select(shared).equals(vaastav_table.select(shared))
