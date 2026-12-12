import csv
import io
from pathlib import Path

import polars as pl
import pytest

from gaffer import storage
from gaffer.history import fpl

_TEAMS = {1: "Arsenal", 2: "Burnley", 3: "Chelsea"}
_COUNT_COLUMNS = (
    "minutes",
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
)


def _player_row(element: int, *, fixture: int, gameweek: int, opponent: int, home: bool, **stats: object) -> dict:
    row: dict[str, object] = {
        "name": f"Player {element}",
        "element": element,
        "fixture": fixture,
        "GW": gameweek,
        "round": gameweek,
        "kickoff_time": "2024-08-17T14:00:00Z",
        "opponent_team": opponent,
        "was_home": home,
        "team_h_score": 2,
        "team_a_score": 1,
        "value": 55,
    }
    for column in _COUNT_COLUMNS:
        row[column] = 0
    for column in ("influence", "creativity", "threat", "ict_index"):
        row[column] = "0.0"
    return row | stats


def _match(fixture: int, gameweek: int, *, home: tuple[int, int], away: tuple[int, int], **stats: object) -> list[dict]:
    """One row for each side of a fixture: `home` and `away` are (team, element)."""
    (home_team, home_element), (away_team, away_element) = home, away
    return [
        _player_row(home_element, fixture=fixture, gameweek=gameweek, opponent=away_team, home=True, **stats),
        _player_row(away_element, fixture=fixture, gameweek=gameweek, opponent=home_team, home=False, **stats),
    ]


def _write_csv(path: Path, rows: list[dict], *, encoding: str = "utf-8") -> None:
    columns = list(dict.fromkeys(column for row in rows for column in row))
    out = io.StringIO()
    writer = csv.DictWriter(out, columns)
    writer.writeheader()
    writer.writerows(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(out.getvalue().encode(encoding))


def _write_season(
    history_dir: Path,
    season: str,
    gameweek_rows: list[dict],
    *,
    element_types: dict[int, int] | None = None,
    with_teams_file: bool = True,
    encoding: str = "utf-8",
) -> None:
    elements = sorted({row["element"] for row in gameweek_rows})
    types = element_types or {}
    players = [
        {"id": e, "code": 1000 + e, "element_type": types.get(e, 3), "web_name": f"Web {e}", "team": 1}
        for e in elements
    ]
    season_dir = history_dir / season
    _write_csv(season_dir / "gws" / "merged_gw.csv", gameweek_rows, encoding=encoding)
    _write_csv(season_dir / "players_raw.csv", players)
    if with_teams_file:
        _write_csv(season_dir / "teams.csv", [{"id": i, "name": n, "short_name": n[:3]} for i, n in _TEAMS.items()])


def _write_team_list(history_dir: Path, season: str, teams: dict[int, str] = _TEAMS) -> None:
    rows = [{"season": season, "team": i, "team_name": n} for i, n in teams.items()]
    _write_csv(history_dir / "master_team_list.csv", rows)


def _load(history_dir: Path, *seasons: str) -> pl.DataFrame:
    return fpl.load_player_fixtures(history_dir, seasons=seasons)


def test_every_season_loads_into_the_same_schema(tmp_path: Path) -> None:
    _write_season(tmp_path, "2016-17", _match(1, 1, home=(1, 10), away=(2, 20)), with_teams_file=False)
    xg = {"expected_goals": "0.3", "expected_assists": "0.1", "expected_goal_involvements": "0.4"}
    _write_season(tmp_path, "2025-26", _match(1, 1, home=(1, 10), away=(2, 20), **xg, expected_goals_conceded="1.2"))
    _write_team_list(tmp_path, "2016-17")

    early, late = _load(tmp_path, "2016-17"), _load(tmp_path, "2025-26")

    assert early.columns == fpl.PLAYER_FIXTURES_SCHEMA
    assert early.schema == late.schema


def test_seasons_are_stacked_into_one_table(tmp_path: Path) -> None:
    for season in ("2023-24", "2024-25"):
        _write_season(tmp_path, season, _match(1, 1, home=(1, 10), away=(2, 20)))

    table = _load(tmp_path, "2023-24", "2024-25")

    assert table.get_column("season").to_list() == ["2023-24", "2023-24", "2024-25", "2024-25"]


def test_asking_for_no_seasons_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no seasons given"):
        _load(tmp_path)


def test_a_season_with_no_gameweeks_yet_gives_no_rows(tmp_path: Path) -> None:
    header = ",".join(_player_row(1, fixture=1, gameweek=1, opponent=2, home=True))
    storage.save_file(tmp_path / "2026-27" / "gws" / "merged_gw.csv", f"{header}\n".encode())
    _write_csv(tmp_path / "2026-27" / "players_raw.csv", [{"id": 1, "code": 1, "element_type": 1, "web_name": "A"}])
    _write_csv(tmp_path / "2026-27" / "teams.csv", [{"id": 1, "name": "Arsenal"}])

    assert _load(tmp_path, "2026-27").is_empty()


def test_early_seasons_are_read_as_latin_1(tmp_path: Path) -> None:
    rows = _match(1, 1, home=(1, 10), away=(2, 20), name="Abdoulaye_Doucouré")
    _write_season(tmp_path, "2016-17", rows, with_teams_file=False, encoding="latin-1")
    _write_team_list(tmp_path, "2016-17")

    assert _load(tmp_path, "2016-17").height == 2


def test_team_and_opponent_come_from_the_other_side_of_the_fixture(tmp_path: Path) -> None:
    _write_season(tmp_path, "2024-25", _match(1, 1, home=(3, 10), away=(1, 20)))

    table = _load(tmp_path, "2024-25").sort("element")

    assert table.select("team_id", "team_name", "opponent_id", "opponent_name", "is_home").rows() == [
        (3, "Chelsea", 1, "Arsenal", True),
        (1, "Arsenal", 3, "Chelsea", False),
    ]


def test_seasons_without_a_teams_file_take_names_from_the_master_team_list(tmp_path: Path) -> None:
    _write_season(tmp_path, "2017-18", _match(1, 1, home=(1, 10), away=(2, 20)), with_teams_file=False)
    _write_team_list(tmp_path, "2017-18", {1: "Arsenal", 2: "Bournemouth"})

    table = _load(tmp_path, "2017-18").sort("element")

    assert table.get_column("team_name").to_list() == ["Arsenal", "Bournemouth"]


def test_a_team_with_no_name_raises(tmp_path: Path) -> None:
    _write_season(tmp_path, "2024-25", _match(1, 1, home=(1, 10), away=(9, 20)))

    with pytest.raises(ValueError, match=r"2024-25: no name for team ids \[9\]"):
        _load(tmp_path, "2024-25")


def test_a_fixture_with_rows_for_only_one_side_raises(tmp_path: Path) -> None:
    rows = _match(1, 1, home=(1, 10), away=(2, 20))[:1]
    _write_season(tmp_path, "2024-25", rows)

    with pytest.raises(ValueError, match=r"2024-25: cannot tell whose side fixtures \[1\]"):
        _load(tmp_path, "2024-25")


def test_2019_20_post_restart_gameweeks_are_renumbered_and_the_season_flagged(tmp_path: Path) -> None:
    rows = _match(1, 29, home=(1, 10), away=(2, 20)) + _match(2, 39, home=(2, 20), away=(1, 10))
    _write_season(tmp_path, "2019-20", rows)
    _write_season(tmp_path, "2020-21", _match(1, 38, home=(1, 10), away=(2, 20)))

    table = _load(tmp_path, "2019-20", "2020-21")

    assert table.select("season", "gameweek", "interrupted_season").unique().sort("season", "gameweek").rows() == [
        ("2019-20", 29, True),
        ("2019-20", 30, True),
        ("2020-21", 38, False),
    ]


def test_fixtures_never_played_are_dropped(tmp_path: Path) -> None:
    postponed = _match(1, 29, home=(1, 10), away=(2, 20), team_h_score="", team_a_score="")
    _write_season(tmp_path, "2019-20", postponed + _match(1, 39, home=(1, 10), away=(2, 20)))

    table = _load(tmp_path, "2019-20")

    assert table.get_column("gameweek").to_list() == [30, 30]


def test_positions_come_from_element_type(tmp_path: Path) -> None:
    rows = _match(1, 1, home=(1, 10), away=(2, 20)) + _match(2, 1, home=(1, 11), away=(2, 21))
    _write_season(tmp_path, "2024-25", rows, element_types={10: 1, 20: 2, 11: 3, 21: 4})

    table = _load(tmp_path, "2024-25").sort("element")

    assert table.get_column("position").to_list() == ["GK", "MID", "DEF", "FWD"]


def test_assistant_managers_are_dropped(tmp_path: Path) -> None:
    _write_season(tmp_path, "2024-25", _match(1, 1, home=(1, 10), away=(2, 20)), element_types={20: 5})

    assert _load(tmp_path, "2024-25").get_column("element").to_list() == [10]


def test_an_unknown_element_type_raises(tmp_path: Path) -> None:
    _write_season(tmp_path, "2024-25", _match(1, 1, home=(1, 10), away=(2, 20)), element_types={20: 7})

    with pytest.raises(ValueError, match=r"2024-25: unknown element_type 7"):
        _load(tmp_path, "2024-25")


def test_the_player_code_comes_from_players_raw(tmp_path: Path) -> None:
    _write_season(tmp_path, "2024-25", _match(1, 1, home=(1, 10), away=(2, 20)))

    table = _load(tmp_path, "2024-25").sort("element")

    assert table.select("element", "code", "web_name").rows() == [(10, 1010, "Web 10"), (20, 1020, "Web 20")]


def test_a_player_missing_from_players_raw_raises(tmp_path: Path) -> None:
    _write_season(tmp_path, "2024-25", _match(1, 1, home=(1, 10), away=(2, 20)))
    _write_csv(tmp_path / "2024-25" / "players_raw.csv", [{"id": 10, "code": 1, "element_type": 3, "web_name": "A"}])

    with pytest.raises(ValueError, match=r"2024-25: players missing from players_raw.csv: \[20\]"):
        _load(tmp_path, "2024-25")


def test_exact_duplicate_rows_are_dropped(tmp_path: Path) -> None:
    rows = _match(1, 1, home=(1, 10), away=(2, 20))
    _write_season(tmp_path, "2025-26", rows + rows[:1])

    assert _load(tmp_path, "2025-26").height == 2


def test_two_different_rows_for_one_player_and_fixture_raise(tmp_path: Path) -> None:
    rows = _match(1, 1, home=(1, 10), away=(2, 20))
    _write_season(tmp_path, "2025-26", [*rows, rows[0] | {"total_points": 9}])

    with pytest.raises(ValueError, match=r"2025-26: conflicting rows for \(element, fixture\) \[\(10, 1\)\]"):
        _load(tmp_path, "2025-26")


def test_a_double_gameweek_keeps_both_fixtures(tmp_path: Path) -> None:
    rows = _match(1, 5, home=(1, 10), away=(2, 20)) + _match(2, 5, home=(3, 30), away=(1, 10))
    _write_season(tmp_path, "2024-25", rows)

    table = _load(tmp_path, "2024-25").filter(pl.col("element") == 10)

    assert table.select("gameweek", "fixture_id", "opponent_name").sort("fixture_id").rows() == [
        (5, 1, "Burnley"),
        (5, 2, "Chelsea"),
    ]


def test_opta_columns_are_null_before_fpl_published_them(tmp_path: Path) -> None:
    _write_season(tmp_path, "2021-22", _match(1, 1, home=(1, 10), away=(2, 20)))

    table = _load(tmp_path, "2021-22")

    assert table.select("opta_xg", "opta_xa", "opta_xgi", "opta_xgc", "starts").null_count().row(0) == (2, 2, 2, 2, 2)


def test_opta_columns_are_renamed_from_fpls_expected_stats(tmp_path: Path) -> None:
    xg = {"expected_goals": "0.31", "expected_assists": "0.12", "expected_goal_involvements": "0.43"}
    _write_season(tmp_path, "2022-23", _match(1, 1, home=(1, 10), away=(2, 20), **xg, expected_goals_conceded="1.5"))

    table = _load(tmp_path, "2022-23")

    assert table.select("opta_xg", "opta_xa", "opta_xgi", "opta_xgc").row(0) == (0.31, 0.12, 0.43, 1.5)


def test_price_is_in_millions(tmp_path: Path) -> None:
    _write_season(tmp_path, "2024-25", _match(1, 1, home=(1, 10), away=(2, 20), value=105))

    assert _load(tmp_path, "2024-25").get_column("price").to_list() == [10.5, 10.5]


def test_an_unknown_season_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown season '2015-16'"):
        _load(tmp_path, "2015-16")


def test_a_cell_of_the_wrong_type_raises_naming_the_file(tmp_path: Path) -> None:
    _write_season(tmp_path, "2024-25", _match(1, 1, home=(1, 10), away=(2, 20), minutes="ninety"))

    with pytest.raises(ValueError, match=r"2024-25/gws/merged_gw.csv: could not parse `ninety`"):
        _load(tmp_path, "2024-25")


def test_a_missing_column_raises_naming_the_file(tmp_path: Path) -> None:
    _write_season(tmp_path, "2024-25", _match(1, 1, home=(1, 10), away=(2, 20)))
    _write_csv(tmp_path / "2024-25" / "players_raw.csv", [{"id": 10, "element_type": 3, "web_name": "A"}])

    with pytest.raises(ValueError, match=r"2024-25/players_raw.csv: missing columns \['code'\]"):
        _load(tmp_path, "2024-25")


def test_an_empty_cell_in_a_required_column_raises(tmp_path: Path) -> None:
    _write_season(tmp_path, "2024-25", _match(1, 1, home=(1, 10), away=(2, 20), minutes=""))

    with pytest.raises(ValueError, match=r"2024-25/gws/merged_gw.csv: empty cells in \['minutes'\]"):
        _load(tmp_path, "2024-25")
