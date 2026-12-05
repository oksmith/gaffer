import polars as pl
import pytest

from gaffer.dashboard import (
    ALL_POSITIONS,
    DEFAULT_MIN_MINUTES,
    DIFFICULTY_COLOURS,
    FIXTURE_TEXT_COLOUR,
    FixtureCell,
    PlayerFilters,
    columns_to_hide,
    default_min_60_plus,
    default_min_minutes,
    default_order,
    display_name,
    filter_players,
    fixture_hover,
    fixture_label,
    fixture_style,
    hideable_columns,
)


def _players(*rows: dict[str, object]) -> pl.DataFrame:
    base: dict[str, object] = {
        "id": 0,
        "position": "Midfielder",
        "minutes": 900,
        "status": "a",
        "form_starts": 5,
        "form_60_plus": 5,
    }
    return pl.DataFrame([base | row for row in rows])


def _filters(**overrides: object) -> PlayerFilters:
    base: dict[str, object] = {
        "position": ALL_POSITIONS,
        "min_minutes": 0,
        "hide_red": False,
        "hide_yellow": False,
        "min_starts": 0,
        "min_60_plus": 0,
    }
    return PlayerFilters.model_validate(base | overrides)


def _kept_ids(players: pl.DataFrame, filters: PlayerFilters) -> list[int]:
    return sorted(filter_players(players, filters)["id"].to_list())


def test_filter_keeps_everyone_when_every_filter_is_off() -> None:
    players = _players({"id": 1}, {"id": 2, "status": "i", "minutes": 0, "form_starts": None})

    assert _kept_ids(players, _filters()) == [1, 2]


def test_filter_keeps_only_the_chosen_position() -> None:
    players = _players({"id": 1, "position": "Forward"}, {"id": 2, "position": "Defender"})

    assert _kept_ids(players, _filters(position="Forward")) == [1]


def test_filter_minimum_minutes_is_inclusive() -> None:
    players = _players({"id": 1, "minutes": 269}, {"id": 2, "minutes": 270})

    assert _kept_ids(players, _filters(min_minutes=270)) == [2]


@pytest.mark.parametrize("status", ["i", "s", "u", "n"])
def test_filter_hide_red_drops_every_red_status(status: str) -> None:
    players = _players({"id": 1, "status": "a"}, {"id": 2, "status": status})

    assert _kept_ids(players, _filters(hide_red=True)) == [1]


def test_filter_hide_red_keeps_doubtful_players() -> None:
    players = _players({"id": 1, "status": "d"})

    assert _kept_ids(players, _filters(hide_red=True)) == [1]


def test_filter_hide_yellow_drops_doubtful_but_keeps_red() -> None:
    players = _players({"id": 1, "status": "d"}, {"id": 2, "status": "i"})

    assert _kept_ids(players, _filters(hide_yellow=True)) == [2]


def test_filter_minimum_starts_is_inclusive_and_drops_players_without_form() -> None:
    players = _players(
        {"id": 1, "form_starts": 2},
        {"id": 2, "form_starts": 3},
        {"id": 3, "form_starts": None},
    )

    assert _kept_ids(players, _filters(min_starts=3)) == [2]


def test_filter_minimum_60_plus_is_inclusive_and_drops_players_without_form() -> None:
    players = _players(
        {"id": 1, "form_60_plus": 2},
        {"id": 2, "form_60_plus": 3},
        {"id": 3, "form_60_plus": None},
    )

    assert _kept_ids(players, _filters(min_60_plus=3)) == [2]


def test_filter_of_no_players_is_empty() -> None:
    players = _players({"id": 1}).clear()

    assert filter_players(players, _filters(hide_red=True, min_starts=1)).height == 0


def test_filters_reject_a_negative_minimum() -> None:
    with pytest.raises(ValueError, match="min_starts"):
        _filters(min_starts=-1)


def test_default_min_minutes_is_the_floor_once_anyone_has_reached_it() -> None:
    assert default_min_minutes(DEFAULT_MIN_MINUTES) == DEFAULT_MIN_MINUTES
    assert default_min_minutes(DEFAULT_MIN_MINUTES + 500) == DEFAULT_MIN_MINUTES


def test_default_min_minutes_shows_everyone_before_anyone_reaches_the_floor() -> None:
    assert default_min_minutes(DEFAULT_MIN_MINUTES - 1) == 0
    assert default_min_minutes(0) == 0


def test_fixture_label_shows_the_label_and_blank_for_no_fixture() -> None:
    assert fixture_label(FixtureCell(label="ARS (H)", difficulty=4)) == "ARS (H)"
    assert fixture_label(None) == ""


@pytest.mark.parametrize("difficulty", [1, 2, 3, 4, 5])
def test_fixture_style_colours_by_difficulty_with_dark_text(difficulty: int) -> None:
    style = fixture_style(FixtureCell(label="ARS (H)", difficulty=difficulty))

    assert style == {"backgroundColor": DIFFICULTY_COLOURS[difficulty], "color": FIXTURE_TEXT_COLOUR}


def test_fixture_style_leaves_a_blank_gameweek_unstyled() -> None:
    assert fixture_style(None) == {}


@pytest.mark.parametrize("difficulty", [0, 6])
def test_fixture_style_rejects_a_difficulty_outside_fpls_scale(difficulty: int) -> None:
    with pytest.raises(ValueError, match=f"expected an FPL difficulty from 1 to 5, got {difficulty}"):
        fixture_style(FixtureCell(label="ARS (H)", difficulty=difficulty))


def test_fixture_hover_gives_the_difficulty_and_nothing_for_no_fixture() -> None:
    assert fixture_hover(FixtureCell(label="ARS (H)", difficulty=4)) == "Difficulty 4 of 5"
    assert fixture_hover(None) == ""


def test_display_name_drops_the_form_prefix() -> None:
    assert display_name("form_xgi_per_90") == "xgi_per_90"


def test_display_name_shortens_team_short_to_team() -> None:
    assert display_name("team_short") == "team"


def test_display_name_leaves_other_columns_alone() -> None:
    assert display_name("total_points") == "total_points"
    assert display_name("GW14") == "GW14"


def test_hideable_columns_lists_both_views_once_each_with_fixtures_last() -> None:
    columns = hideable_columns(fixture_columns=["GW14", "GW15"])

    assert columns == [
        "name",
        "team",
        "position",
        "price",
        "minutes",
        "total_points",
        "xg_per_90",
        "xa_per_90",
        "xgi_per_90",
        "xgi_w_per_90",
        "defcon_per_90",
        "60_plus",
        "points",
        "GW14",
        "GW15",
    ]


def test_columns_to_hide_skips_choices_the_current_view_does_not_show() -> None:
    hidden = columns_to_hide(selected=["total_points", "defcon_per_90"], shown=["name", "points", "defcon_per_90"])

    assert hidden == ["defcon_per_90"]


def test_columns_to_hide_is_empty_when_nothing_is_selected() -> None:
    assert columns_to_hide(selected=[], shown=["name", "points"]) == []


def test_default_order_puts_the_highest_xg_per_90_first() -> None:
    displayed = pl.DataFrame({"name": ["Low", "High", "Mid"], "xg_per_90": [0.1, 0.9, 0.5]})

    assert default_order(displayed)["name"].to_list() == ["High", "Mid", "Low"]


def test_default_order_puts_players_without_an_xg_per_90_last() -> None:
    displayed = pl.DataFrame({"name": ["None", "Low", "High"], "xg_per_90": [None, 0.1, 0.9]})

    assert default_order(displayed)["name"].to_list() == ["High", "Low", "None"]


def test_default_order_keeps_incoming_order_for_ties() -> None:
    displayed = pl.DataFrame({"name": ["First", "Second"], "xg_per_90": [0.5, 0.5]})

    assert default_order(displayed)["name"].to_list() == ["First", "Second"]


def test_default_order_of_no_players_is_empty() -> None:
    displayed = pl.DataFrame({"name": [], "xg_per_90": []}, schema={"name": pl.String, "xg_per_90": pl.Float64})

    assert default_order(displayed).height == 0


@pytest.mark.parametrize(("form_window", "expected"), [(8, 7), (5, 4), (2, 1), (1, 0)])
def test_default_min_60_plus_allows_one_fixture_short_of_the_window(form_window: int, expected: int) -> None:
    assert default_min_60_plus(form_window) == expected


@pytest.mark.parametrize("form_window", [0, -1])
def test_default_min_60_plus_rejects_a_window_smaller_than_one_fixture(form_window: int) -> None:
    with pytest.raises(ValueError, match=f"form_window must be at least 1, got {form_window}"):
        default_min_60_plus(form_window)
