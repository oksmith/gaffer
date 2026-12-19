from pathlib import Path

import polars as pl
import pytest

from gaffer.history import understat
from support.understat_files import match_row, write_fpl_teams, write_player_file

_TEAMS = ["Arsenal", "Man City", "Spurs", "Wolves"]


def _load(tmp_path: Path) -> pl.DataFrame:
    return understat.load_understat_player_matches(tmp_path / "understat", tmp_path / "fpl")


def _setup(tmp_path: Path, *seasons: str) -> Path:
    """FPL team lists for `seasons`, and every Understat season folder, empty. Returns the Understat folder."""
    for season in seasons or ("2024-25",):
        write_fpl_teams(tmp_path / "fpl", season, _TEAMS)
    for folder in understat.UNDERSTAT_SEASONS:
        (tmp_path / "understat" / folder).mkdir(parents=True)
    return tmp_path / "understat"


def test_one_row_per_player_per_match_in_gaffers_names(tmp_path: Path) -> None:
    understat_dir = _setup(tmp_path)
    row = match_row(
        26905,
        date="2025-04-05",
        home="Wolverhampton Wanderers",
        away="Manchester City",
        h_goals=0,
        a_goals=2,
        time=78,
        position="FWR",
        goals=1,
        shots=3,
        xG=0.89,
        npg=1,
        npxG=0.89,
        xA=0.12,
        assists=0,
        key_passes=2,
        xGChain=1.1,
        xGBuildup=0.2,
    )
    write_player_file(understat_dir, "2024-25", "Phil_Foden_6055.csv", [row])

    table = _load(tmp_path)

    assert table.columns == understat.UNDERSTAT_PLAYER_MATCHES_SCHEMA
    assert table.row(0, named=True) | {"date": str(table.row(0, named=True)["date"])} == {
        "season": "2024-25",
        "date": "2025-04-05",
        "match_id": 26905,
        "understat_id": 6055,
        "player_name": "Phil Foden",
        "home_team": "Wolves",
        "away_team": "Man City",
        "home_goals": 0,
        "away_goals": 2,
        "minutes": 78,
        "position": "FWR",
        "goals": 1,
        "xg": 0.89,
        "npg": 1,
        "npxg": 0.89,
        "xa": 0.12,
        "assists": 0,
        "shots": 3,
        "key_passes": 2,
        "xg_chain": 1.1,
        "xg_buildup": 0.2,
        "source": "vaastav",
    }


def test_an_apostrophe_saved_as_an_html_entity_is_restored(tmp_path: Path) -> None:
    understat_dir = _setup(tmp_path)
    row = match_row(1, date="2024-08-17", home="Arsenal", away="Tottenham")
    write_player_file(understat_dir, "2024-25", "Dara_O&#039;Shea_8756.csv", [row])

    assert _load(tmp_path).get_column("player_name").to_list() == ["Dara O'Shea"]


def test_matches_in_other_leagues_are_dropped(tmp_path: Path) -> None:
    understat_dir = _setup(tmp_path, "2016-17", "2024-25")
    rows = [
        match_row(1, date="2016-09-18", home="Roma", away="Sampdoria"),
        match_row(2, date="2024-08-17", home="Arsenal", away="Tottenham"),
    ]
    write_player_file(understat_dir, "2024-25", "Mohamed_Salah_1250.csv", rows)

    assert _load(tmp_path).get_column("match_id").to_list() == [2]


def test_a_premier_league_match_against_a_team_missing_from_the_map_raises(tmp_path: Path) -> None:
    understat_dir = _setup(tmp_path)
    write_player_file(
        understat_dir,
        "2024-25",
        "Bukayo_Saka_7322.csv",
        [match_row(1, date="2024-08-17", home="Arsenal", away="Gunners FC")],
    )

    with pytest.raises(ValueError, match=r"2024-25: Premier League matches against unknown teams \['Gunners FC'\]"):
        _load(tmp_path)


def test_seasons_gaffer_does_not_know_are_dropped(tmp_path: Path) -> None:
    understat_dir = _setup(tmp_path)
    rows = [
        match_row(1, date="2015-08-08", home="Arsenal", away="Tottenham"),
        match_row(2, date="2024-08-17", home="Arsenal", away="Tottenham"),
    ]
    write_player_file(understat_dir, "2024-25", "Bukayo_Saka_7322.csv", rows)

    assert _load(tmp_path).get_column("season").to_list() == ["2024-25"]


def test_a_match_in_several_folders_comes_from_the_latest(tmp_path: Path) -> None:
    understat_dir = _setup(tmp_path, "2021-22")
    for folder, xg in (("2021-22", 0.5), ("2023-24", 0.6), ("2022-23", 0.55)):
        row = match_row(1, date="2021-08-14", home="Arsenal", away="Tottenham", xG=xg)
        write_player_file(understat_dir, folder, "Bukayo_Saka_7322.csv", [row])

    assert _load(tmp_path).select("match_id", "xg").rows() == [(1, 0.6)]


def test_a_missing_folder_raises_with_how_to_fetch_it(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="run `uv run fetch-understat-history`"):
        _load(tmp_path)


def test_a_bad_cell_raises_naming_the_file(tmp_path: Path) -> None:
    understat_dir = _setup(tmp_path)
    row = match_row(1, date="2024-08-17", home="Arsenal", away="Tottenham", xG="lots")
    write_player_file(understat_dir, "2024-25", "Bukayo_Saka_7322.csv", [row])

    with pytest.raises(ValueError, match="2024-25/Bukayo_Saka_7322.csv"):
        _load(tmp_path)


def test_folders_without_player_files_raise(tmp_path: Path) -> None:
    _setup(tmp_path)

    with pytest.raises(ValueError, match="no Understat player files"):
        _load(tmp_path)
