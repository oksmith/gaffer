from gaffer.transform import (
    PLAYERS_SCHEMA,
    TEAM_FIXTURES_SCHEMA,
    Bootstrap,
    Element,
    ElementType,
    Fixture,
    Team,
    build_players,
    build_team_fixtures,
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
