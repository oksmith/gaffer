import json
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest

from gaffer.transform import (
    FORM_SCHEMA,
    GAMEWEEK_FIXTURES_SCHEMA,
    PLAYER_HISTORY_SCHEMA,
    PLAYERS_SCHEMA,
    TEAM_FIXTURES_SCHEMA,
    Bootstrap,
    Element,
    ElementSummary,
    ElementType,
    Event,
    Fixture,
    PlayerFixtureStats,
    Team,
    build_fixture_planner,
    build_fixture_strip,
    build_form,
    build_gameweek_fixtures,
    build_player_history,
    build_players,
    build_team_fixtures,
    load_fixture_strip,
    load_next_gameweek,
    load_next_gameweek_fixtures,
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
    return Bootstrap(elements=elements, teams=teams, element_types=element_types, events=[])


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
    kickoff = datetime(2026, 12, 12, 15, 0, tzinfo=UTC)
    fixtures = [
        Fixture(
            id=50,
            event=5,
            kickoff_time=kickoff,
            team_h=1,
            team_a=2,
            team_h_difficulty=2,
            team_a_difficulty=4,
            finished=False,
        )
    ]
    teams = [Team(id=1, name="Arsenal", short_name="ARS"), Team(id=2, name="Liverpool", short_name="LIV")]

    team_fixtures = build_team_fixtures(fixtures, teams).sort("team_id")

    assert team_fixtures.height == 2

    home = team_fixtures.row(0, named=True)
    assert home["fixture_id"] == 50
    assert home["team_id"] == 1
    assert home["team_short"] == "ARS"
    assert home["opponent_id"] == 2
    assert home["opponent_short"] == "LIV"
    assert home["is_home"] is True
    assert home["difficulty"] == 2
    assert home["gameweek"] == 5
    assert home["kickoff_time"] == kickoff
    assert home["finished"] is False

    away = team_fixtures.row(1, named=True)
    assert away["fixture_id"] == 50
    assert away["team_id"] == 2
    assert away["team_short"] == "LIV"
    assert away["opponent_id"] == 1
    assert away["opponent_short"] == "ARS"
    assert away["is_home"] is False
    assert away["difficulty"] == 4
    assert away["kickoff_time"] == kickoff


def test_team_fixtures_schema_contract() -> None:
    fixtures = [
        Fixture(
            id=1,
            event=1,
            kickoff_time=None,
            team_h=1,
            team_a=2,
            team_h_difficulty=2,
            team_a_difficulty=4,
            finished=False,
        )
    ]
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


def _history(*stats: PlayerFixtureStats) -> pl.DataFrame:
    return build_player_history([ElementSummary(history=list(stats))])


def _kickoff(day: int) -> str:
    return f"2026-09-{day:02d}T15:00:00Z"


def test_form_uses_each_players_most_recent_fixtures_by_kickoff_not_input_order() -> None:
    history = _history(
        _fixture_stats(fixture=103, kickoff_time=_kickoff(3), total_points=3),
        _fixture_stats(fixture=101, kickoff_time=_kickoff(1), total_points=100),
        _fixture_stats(fixture=102, kickoff_time=_kickoff(2), total_points=2),
    )

    form = build_form(history, last_n=2)

    assert form["form_points"].to_list() == [5]


def test_form_windows_each_player_independently() -> None:
    history = _history(
        _fixture_stats(element=1, fixture=101, kickoff_time=_kickoff(1), minutes=10),
        _fixture_stats(element=1, fixture=102, kickoff_time=_kickoff(2), minutes=20),
        _fixture_stats(element=2, fixture=101, kickoff_time=_kickoff(1), minutes=30),
        _fixture_stats(element=2, fixture=102, kickoff_time=_kickoff(2), minutes=40),
    )

    form = build_form(history, last_n=1).sort("player_id")

    assert form.select("player_id", "form_minutes").rows() == [(1, 20), (2, 40)]


def test_form_uses_all_available_fixtures_when_history_is_shorter_than_window() -> None:
    history = _history(_fixture_stats(fixture=101, kickoff_time=_kickoff(1), minutes=90))

    row = build_form(history, last_n=5).row(0, named=True)

    assert row["form_fixtures"] == 1
    assert row["form_minutes"] == 90


def test_form_counts_starts_and_60_minute_appearances() -> None:
    history = _history(
        _fixture_stats(fixture=101, kickoff_time=_kickoff(1), starts=1, minutes=90),
        _fixture_stats(fixture=102, kickoff_time=_kickoff(2), starts=1, minutes=59),
        _fixture_stats(fixture=103, kickoff_time=_kickoff(3), starts=0, minutes=60),
        _fixture_stats(fixture=104, kickoff_time=_kickoff(4), starts=0, minutes=12),
    )

    row = build_form(history, last_n=4).row(0, named=True)

    assert row["form_starts"] == 2
    assert row["form_60_plus"] == 2


def test_form_per_90s_are_over_the_window_and_rounded_to_4dp() -> None:
    history = _history(
        _fixture_stats(fixture=101, kickoff_time=_kickoff(1), minutes=90, expected_goals="5.00"),
        _fixture_stats(fixture=102, kickoff_time=_kickoff(2), minutes=45, expected_goals="0.50"),
        _fixture_stats(fixture=103, kickoff_time=_kickoff(3), minutes=32, expected_goals="0.50"),
    )

    form = build_form(history, last_n=2)

    assert form["form_xg_per_90"].to_list() == [1.1688]  # 1.00 / (77 / 90), rounded


def test_form_per_90s_are_null_when_no_minutes_played_in_window() -> None:
    history = _history(
        _fixture_stats(fixture=101, kickoff_time=_kickoff(1), minutes=90),
        _fixture_stats(fixture=102, kickoff_time=_kickoff(2), minutes=0, expected_goals="0.00"),
    )

    row = build_form(history, last_n=1).row(0, named=True)

    assert row["form_xg_per_90"] is None
    assert row["form_xa_per_90"] is None
    assert row["form_xgi_per_90"] is None
    assert row["form_defcon_per_90"] is None


def test_form_is_empty_with_full_schema_before_any_fixture_is_played() -> None:
    form = build_form(build_player_history([]), last_n=5)

    assert form.height == 0
    assert form.columns == FORM_SCHEMA


def test_form_schema_contract() -> None:
    form = build_form(_history(_fixture_stats()), last_n=5)

    assert form.columns == FORM_SCHEMA


@pytest.mark.parametrize("last_n", [0, -1])
def test_form_rejects_a_window_smaller_than_one_fixture(last_n: int) -> None:
    with pytest.raises(ValueError, match=f"last_n must be at least 1, got {last_n}"):
        build_form(_history(_fixture_stats()), last_n=last_n)


def test_defcon_per_90_is_rounded_to_4dp() -> None:
    bootstrap = _bootstrap([_element(id=1, minutes=77, defensive_contribution=1)])
    players = build_players(bootstrap)

    assert players["defcon_per_90"].to_list() == [1.1688]  # 1 / (77 / 90), rounded


def test_form_defcon_per_90_is_rounded_to_4dp() -> None:
    history = _history(_fixture_stats(fixture=101, kickoff_time=_kickoff(1), minutes=77, defensive_contribution=1))

    form = build_form(history, last_n=1)

    assert form["form_defcon_per_90"].to_list() == [1.1688]  # 1 / (77 / 90), rounded


_STRIP_TEAMS = [
    Team(id=1, name="Arsenal", short_name="ARS"),
    Team(id=2, name="Bournemouth", short_name="BOU"),
    Team(id=3, name="Chelsea", short_name="CHE"),
]


def _fixture(
    *,
    event: int | None,
    home: int,
    away: int,
    home_difficulty: int = 3,
    away_difficulty: int = 3,
    fixture_id: int = 1,
    kickoff: datetime | None = None,
) -> Fixture:
    return Fixture(
        id=fixture_id,
        event=event,
        kickoff_time=kickoff,
        team_h=home,
        team_a=away,
        team_h_difficulty=home_difficulty,
        team_a_difficulty=away_difficulty,
        finished=False,
    )


def _strip(fixtures: list[Fixture], *, first_gameweek: int = 14, gameweek_count: int = 2) -> pl.DataFrame:
    team_fixtures = build_team_fixtures(fixtures, _STRIP_TEAMS)
    return build_fixture_strip(team_fixtures, first_gameweek=first_gameweek, gameweek_count=gameweek_count)


def _cell(strip: pl.DataFrame, *, team_id: int, column: str) -> dict[str, object] | None:
    return strip.filter(pl.col("team_id") == team_id)[column].item()


def test_fixture_strip_has_a_column_per_gameweek_from_the_first() -> None:
    strip = _strip([_fixture(event=14, home=1, away=2)], first_gameweek=14, gameweek_count=3)

    assert strip.columns == ["team_id", "GW14", "GW15", "GW16"]


def test_fixture_strip_labels_venue_and_keeps_each_teams_own_difficulty() -> None:
    strip = _strip([_fixture(event=14, home=1, away=2, home_difficulty=2, away_difficulty=5)])

    assert _cell(strip, team_id=1, column="GW14") == {"label": "BOU (H)", "difficulty": 2}
    assert _cell(strip, team_id=2, column="GW14") == {"label": "ARS (A)", "difficulty": 5}


def test_fixture_strip_leaves_a_blank_gameweek_empty() -> None:
    strip = _strip([_fixture(event=14, home=1, away=2), _fixture(event=15, home=2, away=3)])

    assert _cell(strip, team_id=1, column="GW15") is None


def test_fixture_strip_scores_a_double_gameweek_one_below_its_easier_fixture() -> None:
    strip = _strip(
        [
            _fixture(event=14, home=1, away=3, home_difficulty=4),
            _fixture(event=14, home=2, away=1, away_difficulty=3),
        ]
    )

    assert _cell(strip, team_id=1, column="GW14") == {"label": "BOU (A), CHE (H)", "difficulty": 2}


def test_fixture_strip_scores_a_double_gameweek_with_a_difficulty_1_fixture_as_0() -> None:
    strip = _strip(
        [
            _fixture(event=14, home=1, away=3, home_difficulty=1),
            _fixture(event=14, home=2, away=1, away_difficulty=4),
        ]
    )

    assert _cell(strip, team_id=1, column="GW14") == {"label": "BOU (A), CHE (H)", "difficulty": 0}


def test_fixture_strip_ignores_fixtures_outside_the_window_and_unscheduled_ones() -> None:
    strip = _strip(
        [
            _fixture(event=13, home=1, away=2),
            _fixture(event=16, home=1, away=2),
            _fixture(event=None, home=1, away=3),
            _fixture(event=14, home=2, away=3),
        ]
    )

    assert _cell(strip, team_id=1, column="GW14") is None
    assert _cell(strip, team_id=1, column="GW15") is None


def test_fixture_strip_keeps_columns_past_the_last_scheduled_gameweek() -> None:
    strip = _strip([_fixture(event=38, home=1, away=2)], first_gameweek=38, gameweek_count=3)

    assert strip.columns == ["team_id", "GW38", "GW39", "GW40"]
    assert _cell(strip, team_id=1, column="GW39") is None


def test_fixture_strip_gives_every_team_a_row_even_with_no_fixtures_in_the_window() -> None:
    strip = _strip([_fixture(event=1, home=1, away=2)], first_gameweek=14, gameweek_count=2)

    assert strip["team_id"].sort().to_list() == [1, 2]
    assert strip.columns == ["team_id", "GW14", "GW15"]
    assert strip["GW14"].null_count() == 2


@pytest.mark.parametrize("gameweek_count", [0, -1])
def test_fixture_strip_rejects_fewer_than_one_gameweek(gameweek_count: int) -> None:
    with pytest.raises(ValueError, match=f"gameweek_count must be at least 1, got {gameweek_count}"):
        _strip([_fixture(event=14, home=1, away=2)], gameweek_count=gameweek_count)


def _write_raw(raw_dir: Path, *, events: list[Event], fixtures: list[Fixture]) -> None:
    bootstrap = {
        "elements": [],
        "teams": [t.model_dump() for t in _STRIP_TEAMS],
        "element_types": [],
        "events": [e.model_dump() for e in events],
    }
    (raw_dir / "bootstrap.json").write_text(json.dumps(bootstrap), encoding="utf-8")
    (raw_dir / "fixtures.json").write_text(json.dumps([f.model_dump(mode="json") for f in fixtures]), encoding="utf-8")


def test_load_fixture_strip_starts_from_fpls_next_gameweek(tmp_path: Path) -> None:
    _write_raw(
        tmp_path,
        events=[Event(id=13, is_next=False), Event(id=14, is_next=True)],
        fixtures=[_fixture(event=13, home=1, away=2), _fixture(event=14, home=1, away=3)],
    )

    strip = load_fixture_strip(tmp_path)

    assert strip.columns[1] == "GW14"
    assert _cell(strip, team_id=1, column="GW14") == {"label": "CHE (H)", "difficulty": 3}


def test_load_fixture_strip_rejects_a_season_with_no_next_gameweek(tmp_path: Path) -> None:
    _write_raw(tmp_path, events=[Event(id=38, is_next=False)], fixtures=[])

    with pytest.raises(ValueError, match=r"expected exactly one next gameweek in bootstrap events, got \[\]"):
        load_fixture_strip(tmp_path)


def _kickoff_at(day: int, hour: int) -> datetime:
    return datetime(2026, 12, day, hour, 0, tzinfo=UTC)


def _gameweek_fixtures(fixtures: list[Fixture], *, gameweek: int = 14) -> pl.DataFrame:
    return build_gameweek_fixtures(build_team_fixtures(fixtures, _STRIP_TEAMS), _STRIP_TEAMS, gameweek=gameweek)


def test_gameweek_fixtures_has_one_row_per_fixture_with_each_sides_own_difficulty() -> None:
    kickoff = _kickoff_at(12, 15)
    fixtures = _gameweek_fixtures(
        [_fixture(event=14, home=1, away=2, home_difficulty=2, away_difficulty=5, fixture_id=7, kickoff=kickoff)]
    )

    assert fixtures.rows(named=True) == [
        {
            "fixture_id": 7,
            "kickoff_time": kickoff,
            "home_team": "Arsenal",
            "home_difficulty": 2,
            "away_team": "Bournemouth",
            "away_difficulty": 5,
        }
    ]


def test_gameweek_fixtures_keeps_only_the_chosen_gameweek() -> None:
    fixtures = _gameweek_fixtures(
        [
            _fixture(event=13, home=1, away=2, fixture_id=1),
            _fixture(event=14, home=2, away=3, fixture_id=2),
            _fixture(event=15, home=3, away=1, fixture_id=3),
            _fixture(event=None, home=1, away=3, fixture_id=4),
        ]
    )

    assert fixtures["fixture_id"].to_list() == [2]


def test_gameweek_fixtures_lists_both_of_a_double_gameweek_teams_fixtures() -> None:
    fixtures = _gameweek_fixtures(
        [
            _fixture(event=14, home=1, away=2, fixture_id=1, kickoff=_kickoff_at(12, 15)),
            _fixture(event=14, home=3, away=1, fixture_id=2, kickoff=_kickoff_at(15, 20)),
        ]
    )

    assert fixtures.select("home_team", "away_team").rows() == [("Arsenal", "Bournemouth"), ("Chelsea", "Arsenal")]


def test_gameweek_fixtures_are_ordered_by_kickoff_with_unscheduled_times_last() -> None:
    fixtures = _gameweek_fixtures(
        [
            _fixture(event=14, home=1, away=2, fixture_id=1, kickoff=None),
            _fixture(event=14, home=2, away=3, fixture_id=2, kickoff=_kickoff_at(13, 14)),
            _fixture(event=14, home=3, away=1, fixture_id=3, kickoff=_kickoff_at(12, 15)),
        ]
    )

    assert fixtures["fixture_id"].to_list() == [3, 2, 1]
    assert fixtures["kickoff_time"].to_list()[-1] is None


def test_gameweek_fixtures_kickoff_is_a_utc_datetime_even_when_none_are_scheduled() -> None:
    fixtures = _gameweek_fixtures([_fixture(event=14, home=1, away=2, kickoff=None)])

    assert fixtures["kickoff_time"].dtype == pl.Datetime("us", "UTC")


def test_gameweek_fixtures_is_empty_with_full_schema_for_a_blank_gameweek() -> None:
    fixtures = _gameweek_fixtures([_fixture(event=13, home=1, away=2)])

    assert fixtures.is_empty()
    assert fixtures.columns == GAMEWEEK_FIXTURES_SCHEMA


def test_gameweek_fixtures_schema_contract() -> None:
    fixtures = _gameweek_fixtures([_fixture(event=14, home=1, away=2)])

    assert fixtures.columns == GAMEWEEK_FIXTURES_SCHEMA


def test_load_next_gameweek_fixtures_uses_fpls_next_gameweek(tmp_path: Path) -> None:
    _write_raw(
        tmp_path,
        events=[Event(id=13, is_next=False), Event(id=14, is_next=True)],
        fixtures=[
            _fixture(event=13, home=1, away=2, fixture_id=1, kickoff=_kickoff_at(5, 15)),
            _fixture(event=14, home=1, away=3, fixture_id=2, kickoff=_kickoff_at(12, 15)),
        ],
    )

    fixtures = load_next_gameweek_fixtures(tmp_path)

    assert fixtures["fixture_id"].to_list() == [2]
    assert fixtures["kickoff_time"].to_list() == [_kickoff_at(12, 15)]


def test_load_next_gameweek_fixtures_rejects_a_season_with_no_next_gameweek(tmp_path: Path) -> None:
    _write_raw(tmp_path, events=[Event(id=38, is_next=False)], fixtures=[])

    with pytest.raises(ValueError, match=r"expected exactly one next gameweek in bootstrap events, got \[\]"):
        load_next_gameweek_fixtures(tmp_path)


_PLANNER_TEAMS = [
    Team(id=1, name="Arsenal", short_name="ARS"),
    Team(id=2, name="Bournemouth", short_name="BOU"),
    Team(id=3, name="Chelsea", short_name="CHE"),
    Team(id=4, name="Everton", short_name="EVE"),
]


def _planner(fixtures: list[Fixture], *, first_gameweek: int = 14, gameweek_count: int = 2) -> pl.DataFrame:
    team_fixtures = build_team_fixtures(fixtures, _PLANNER_TEAMS)
    return build_fixture_planner(team_fixtures, first_gameweek=first_gameweek, gameweek_count=gameweek_count)


def _planner_row(planner: pl.DataFrame, team_short: str) -> dict[str, object]:
    return planner.filter(pl.col("team_short") == team_short).row(0, named=True)


def test_fixture_planner_has_a_row_per_team_with_a_column_per_gameweek_then_the_summary() -> None:
    planner = _planner([_fixture(event=14, home=1, away=2), _fixture(event=15, home=3, away=4)], gameweek_count=3)

    assert planner.columns == ["team_short", "GW14", "GW15", "GW16", "average_difficulty", "games"]
    assert sorted(planner["team_short"].to_list()) == ["ARS", "BOU", "CHE", "EVE"]


def test_fixture_planner_cells_are_the_strip_cells() -> None:
    planner = _planner([_fixture(event=14, home=1, away=2, home_difficulty=2, away_difficulty=5)])

    assert _planner_row(planner, "ARS")["GW14"] == {"label": "BOU (H)", "difficulty": 2}


def test_fixture_planner_averages_only_the_gameweeks_a_team_plays_in() -> None:
    planner = _planner([_fixture(event=14, home=1, away=2, home_difficulty=2)], gameweek_count=2)

    ars = _planner_row(planner, "ARS")
    assert ars["average_difficulty"] == 2.0
    assert ars["games"] == 1


def test_fixture_planner_counts_a_double_gameweek_once_at_its_adjusted_score() -> None:
    planner = _planner(
        [
            _fixture(event=14, home=1, away=2, home_difficulty=3, fixture_id=1),
            _fixture(event=14, home=3, away=1, away_difficulty=4, fixture_id=2),
            _fixture(event=15, home=1, away=4, home_difficulty=4, fixture_id=3),
        ]
    )

    ars = _planner_row(planner, "ARS")
    assert ars["average_difficulty"] == 3.0  # (3 - 1 + 4) / 2
    assert ars["games"] == 2


def test_fixture_planner_puts_the_easiest_run_first_and_breaks_ties_by_team_code() -> None:
    planner = _planner(
        [
            _fixture(event=14, home=1, away=2, home_difficulty=4, away_difficulty=2, fixture_id=1),
            _fixture(event=14, home=3, away=4, home_difficulty=3, away_difficulty=3, fixture_id=2),
        ],
        gameweek_count=1,
    )

    assert planner["team_short"].to_list() == ["BOU", "CHE", "EVE", "ARS"]


def test_fixture_planner_puts_a_team_with_no_games_in_the_window_last() -> None:
    planner = _planner(
        [
            _fixture(event=14, home=1, away=2, home_difficulty=5, away_difficulty=5, fixture_id=1),
            _fixture(event=13, home=3, away=4, fixture_id=2),
        ],
        gameweek_count=1,
    )

    che = _planner_row(planner, "CHE")
    assert che["average_difficulty"] is None
    assert che["games"] == 0
    assert planner["team_short"].to_list()[-2:] == ["CHE", "EVE"]


@pytest.mark.parametrize("gameweek_count", [0, -1])
def test_fixture_planner_rejects_fewer_than_one_gameweek(gameweek_count: int) -> None:
    with pytest.raises(ValueError, match=f"gameweek_count must be at least 1, got {gameweek_count}"):
        _planner([_fixture(event=14, home=1, away=2)], gameweek_count=gameweek_count)


def test_load_next_gameweek_is_fpls_next_gameweek(tmp_path: Path) -> None:
    _write_raw(tmp_path, events=[Event(id=13, is_next=False), Event(id=14, is_next=True)], fixtures=[])

    assert load_next_gameweek(tmp_path) == 14


def test_load_next_gameweek_rejects_a_season_with_no_next_gameweek(tmp_path: Path) -> None:
    _write_raw(tmp_path, events=[Event(id=38, is_next=False)], fixtures=[])

    with pytest.raises(ValueError, match=r"expected exactly one next gameweek in bootstrap events, got \[\]"):
        load_next_gameweek(tmp_path)


def test_weighted_xgi_per_90_counts_an_assist_at_seven_tenths_of_a_goal() -> None:
    bootstrap = _bootstrap([_element(id=1, minutes=90, expected_goals="1.00", expected_assists="0.50")])

    players = build_players(bootstrap)

    assert players["xgi_w_per_90"].to_list() == [1.35]


def test_weighted_xgi_per_90_is_null_for_zero_minutes_and_rounded_to_4dp() -> None:
    bootstrap = _bootstrap(
        [
            _element(id=1, minutes=0, expected_goals="0.00", expected_assists="0.00"),
            _element(id=2, minutes=77, expected_goals="1.00", expected_assists="0.00"),
        ]
    )

    players = build_players(bootstrap).sort("id")

    assert players["xgi_w_per_90"].to_list() == [None, 1.1688]


def test_form_weighted_xgi_per_90_counts_an_assist_at_seven_tenths_of_a_goal() -> None:
    history = _history(
        _fixture_stats(
            fixture=101, kickoff_time=_kickoff(1), minutes=45, expected_goals="0.50", expected_assists="0.00"
        ),
        _fixture_stats(
            fixture=102, kickoff_time=_kickoff(2), minutes=45, expected_goals="0.50", expected_assists="0.50"
        ),
    )

    form = build_form(history, last_n=2)

    assert form["form_xgi_w_per_90"].to_list() == [1.35]


def test_form_weighted_xgi_per_90_is_null_when_no_minutes_played_in_window() -> None:
    history = _history(_fixture_stats(minutes=0, expected_goals="0.00", expected_assists="0.00"))

    form = build_form(history, last_n=1)

    assert form["form_xgi_w_per_90"].to_list() == [None]
