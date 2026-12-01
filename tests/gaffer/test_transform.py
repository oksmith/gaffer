import json
from pathlib import Path

import polars as pl
import pytest

from gaffer.transform import (
    PLAYER_HISTORY_SCHEMA,
    PLAYERS_SCHEMA,
    TEAM_FIXTURES_SCHEMA,
    Bootstrap,
    Element,
    ElementSummary,
    ElementType,
    Fixture,
    PlayerFixtureStats,
    Team,
    build_player_history,
    build_players,
    build_team_fixtures,
    load_player_history,
)


def _element(**overrides: int | str) -> Element:
    base = {
        "id": 1,
        "web_name": "Player",
        "team": 10,
        "element_type": 3,
        "status": "a",
        "now_cost": 55,
        "minutes": 90,
        "total_points": 6,
        "goals_scored": 1,
        "assists": 0,
        "expected_goals": "1.50",
        "expected_assists": "0.20",
        "expected_goal_involvements": "1.70",
        "defensive_contribution": 5,
    }
    base.update(overrides)
    return Element.model_validate(base)


_TEAMS = [Team(id=10, name="Team Ten", short_name="TEN")]
_ELEMENT_TYPES = [ElementType(id=3, singular_name="Midfielder")]


def _bootstrap(
    elements: list[Element],
    teams: list[Team] = _TEAMS,
    element_types: list[ElementType] = _ELEMENT_TYPES,
) -> Bootstrap:
    return Bootstrap(elements=elements, teams=teams, element_types=element_types)


def test_expected_stat_strings_are_cast_to_float_and_sort_numerically() -> None:
    bootstrap = _bootstrap([_element(id=1, expected_goals="9.00"), _element(id=2, expected_goals="10.00")])
    players = build_players(bootstrap)

    assert players["expected_goals"].dtype.is_float()
    sorted_ids = players.sort("expected_goals")["id"].to_list()
    assert sorted_ids == [1, 2]  # 9.0 before 10.0, not lexical "10" before "9"


def test_per_90_is_null_for_zero_minutes_not_inf() -> None:
    bootstrap = _bootstrap(
        [
            _element(id=1, minutes=90, expected_goals="1.80"),
            _element(id=2, minutes=0, expected_goals="0.00"),
        ]
    )
    players = build_players(bootstrap).sort("id")

    assert players["xg_per_90"].to_list() == [1.8, None]


def test_xg_stats_are_rounded_to_4dp() -> None:
    bootstrap = _bootstrap([_element(id=1, minutes=77, expected_goals="1.00")])
    players = build_players(bootstrap)

    assert players["xg_per_90"].to_list() == [1.1688]  # 1.00 / (77 / 90), rounded


def test_unknown_team_and_position_ids_left_join_to_null_not_dropped() -> None:
    bootstrap = _bootstrap([_element(id=1, team=999, element_type=999)])
    players = build_players(bootstrap)

    assert players.height == 1
    row = players.row(0, named=True)
    assert row["team_name"] is None
    assert row["team_short"] is None
    assert row["position"] is None


def test_players_schema_contract() -> None:
    players = build_players(_bootstrap([_element()]))

    assert players.columns == PLAYERS_SCHEMA


def test_team_fixtures_reshapes_one_fixture_into_two_team_rows() -> None:
    fixtures = [Fixture(event=5, team_h=1, team_a=2, team_h_difficulty=2, team_a_difficulty=4, finished=False)]
    teams = [Team(id=1, name="Arsenal", short_name="ARS"), Team(id=2, name="Liverpool", short_name="LIV")]

    team_fixtures = build_team_fixtures(fixtures, teams).sort("team_id")

    assert team_fixtures.height == 2

    home = team_fixtures.row(0, named=True)
    assert home["team_id"] == 1
    assert home["opponent_id"] == 2
    assert home["opponent_short"] == "LIV"
    assert home["is_home"] is True
    assert home["difficulty"] == 2
    assert home["gameweek"] == 5
    assert home["finished"] is False

    away = team_fixtures.row(1, named=True)
    assert away["team_id"] == 2
    assert away["opponent_id"] == 1
    assert away["opponent_short"] == "ARS"
    assert away["is_home"] is False
    assert away["difficulty"] == 4


def test_team_fixtures_schema_contract() -> None:
    fixtures = [Fixture(event=1, team_h=1, team_a=2, team_h_difficulty=2, team_a_difficulty=4, finished=False)]
    teams = [Team(id=1, name="Arsenal", short_name="ARS"), Team(id=2, name="Liverpool", short_name="LIV")]

    team_fixtures = build_team_fixtures(fixtures, teams)

    assert team_fixtures.columns == TEAM_FIXTURES_SCHEMA


def _fixture_stats(**overrides: int | str) -> PlayerFixtureStats:
    base = {
        "element": 1,
        "fixture": 100,
        "round": 1,
        "kickoff_time": "2026-08-15T14:00:00Z",
        "minutes": 90,
        "starts": 1,
        "total_points": 6,
        "goals_scored": 1,
        "assists": 0,
        "expected_goals": "0.75",
        "expected_assists": "0.10",
        "expected_goal_involvements": "0.85",
        "defensive_contribution": 4,
        "bps": 30,  # a real field we don't read, to show it's ignored
    }
    base.update(overrides)
    return PlayerFixtureStats.model_validate(base)


def test_player_history_has_one_row_per_player_per_fixture() -> None:
    summaries = [
        ElementSummary(history=[_fixture_stats(element=1, fixture=100), _fixture_stats(element=1, fixture=101)]),
        ElementSummary(history=[_fixture_stats(element=2, fixture=100)]),
    ]

    history = build_player_history(summaries).sort("player_id", "fixture_id")

    assert history.select("player_id", "fixture_id").rows() == [(1, 100), (1, 101), (2, 100)]


def test_player_history_renames_fields_to_match_other_frames() -> None:
    summaries = [ElementSummary(history=[_fixture_stats(element=7, fixture=55, round=3, defensive_contribution=9)])]

    row = build_player_history(summaries).row(0, named=True)

    assert row["player_id"] == 7
    assert row["fixture_id"] == 55
    assert row["gameweek"] == 3
    assert row["defcon"] == 9


def test_player_history_casts_expected_stat_strings_to_float() -> None:
    summaries = [ElementSummary(history=[_fixture_stats(expected_goals="0.75")])]

    history = build_player_history(summaries)

    assert history["expected_goals"].to_list() == [0.75]


def test_player_history_kickoff_time_is_a_utc_datetime() -> None:
    summaries = [ElementSummary(history=[_fixture_stats(kickoff_time="2026-08-15T14:00:00Z")])]

    history = build_player_history(summaries)

    assert history.schema["kickoff_time"] == pl.Datetime("us", "UTC")


def test_player_history_is_empty_with_full_schema_before_any_fixture_is_played() -> None:
    history = build_player_history([ElementSummary(history=[]), ElementSummary(history=[])])

    assert history.height == 0
    assert history.columns == PLAYER_HISTORY_SCHEMA
    assert history.schema["kickoff_time"] == pl.Datetime("us", "UTC")


def test_player_history_schema_contract() -> None:
    history = build_player_history([ElementSummary(history=[_fixture_stats()])])

    assert history.columns == PLAYER_HISTORY_SCHEMA


def test_player_history_rejects_a_history_row_missing_a_field() -> None:
    with pytest.raises(ValueError, match="starts"):
        PlayerFixtureStats.model_validate({"element": 1, "fixture": 100})


def test_load_player_history_reads_summaries_keyed_by_player_id(tmp_path: Path) -> None:
    raw = {"7": {"history": [_fixture_stats(element=7).model_dump(mode="json")], "fixtures": []}}
    (tmp_path / "element_summaries.json").write_text(json.dumps(raw), encoding="utf-8")

    history = load_player_history(tmp_path)

    assert history["player_id"].to_list() == [7]


def test_load_player_history_rejects_a_non_object_file(tmp_path: Path) -> None:
    (tmp_path / "element_summaries.json").write_text("[]", encoding="utf-8")

    with pytest.raises(TypeError, match="expected a JSON object from element_summaries.json, got list"):
        load_player_history(tmp_path)
