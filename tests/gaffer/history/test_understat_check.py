from pathlib import Path

import polars as pl
import pytest

from gaffer.history import understat, understat_check
from support.understat_files import (
    kaggle_game,
    kaggle_lineup,
    match_row,
    write_kaggle_files,
    write_player_file,
    write_xgtables_files,
    xgtables_appearance,
    xgtables_fixture,
)


def _built(tmp_path: Path, **stats: object) -> pl.DataFrame:
    """The built table, with Saka's 2024-25 match (id 2) holding `stats`."""
    game = kaggle_game(1, date="2016-08-13", home="Arsenal", away="Tottenham")
    write_kaggle_files(tmp_path / "kaggle", [game], [kaggle_lineup(1, 10, "Petr Cech")])
    fixture = xgtables_fixture(2, date="2024-08-17", home="Arsenal", away="Tottenham")
    appearance = xgtables_appearance(2, 7322, "Bukayo Saka", **stats)
    write_xgtables_files(tmp_path / "xgtables" / "2024", [fixture], [appearance])
    return understat.build_understat_player_matches(
        kaggle_dir=tmp_path / "kaggle", xgtables_dir=tmp_path / "xgtables", xgtables_seasons=("2024-25",)
    )


def _vaastav_row(match_id: int = 2, /, **stats: object) -> dict:
    return match_row(match_id, date="2024-08-17", home="Arsenal", away="Tottenham", **stats)


def _compare(tmp_path: Path, built: pl.DataFrame) -> list[tuple]:
    vaastav = understat_check.load_vaastav_player_matches(tmp_path / "vaastav")
    return understat_check.compare_with_vaastav(built, vaastav).rows()


def test_matching_rows_are_counted_as_agreeing(tmp_path: Path) -> None:
    write_player_file(tmp_path / "vaastav", "2024-25", "Bukayo_Saka_7322.csv", [_vaastav_row(xG=0.300001, npxG=0.3)])

    # season, compared, differing, missing, unscored
    assert _compare(tmp_path, _built(tmp_path, xg=0.3)) == [("2024-25", 1, 0, 0, 0)]


@pytest.mark.parametrize("stats", [{"time": 89}, {"goals": 1}, {"xG": 0.2}, {"npxG": 0.2}, {"xA": 0.2}])
def test_a_different_stat_is_counted(tmp_path: Path, stats: dict[str, float]) -> None:
    write_player_file(tmp_path / "vaastav", "2024-25", "Bukayo_Saka_7322.csv", [_vaastav_row(**stats)])

    assert _compare(tmp_path, _built(tmp_path)) == [("2024-25", 1, 1, 0, 0)]


def test_a_player_missing_from_a_built_match_is_counted(tmp_path: Path) -> None:
    write_player_file(tmp_path / "vaastav", "2024-25", "David_Raya_20.csv", [_vaastav_row()])

    assert _compare(tmp_path, _built(tmp_path)) == [("2024-25", 0, 0, 1, 0)]


def test_matches_in_other_leagues_are_ignored(tmp_path: Path) -> None:
    rows = [_vaastav_row(), _vaastav_row(99)]
    write_player_file(tmp_path / "vaastav", "2024-25", "Bukayo_Saka_7322.csv", rows)

    assert _compare(tmp_path, _built(tmp_path)) == [("2024-25", 1, 0, 0, 0)]


def test_a_vaastav_match_with_shots_but_no_xg_is_not_compared(tmp_path: Path) -> None:
    write_player_file(tmp_path / "vaastav", "2024-25", "Bukayo_Saka_7322.csv", [_vaastav_row(shots=2)])

    assert _compare(tmp_path, _built(tmp_path, shots=2, xg=0.4)) == [("2024-25", 0, 0, 0, 1)]


def test_the_latest_folder_wins_where_a_match_is_in_several(tmp_path: Path) -> None:
    for folder, xg in (("2023-24", 0.5), ("2024-25", 0.3)):
        write_player_file(tmp_path / "vaastav", folder, "Bukayo_Saka_7322.csv", [_vaastav_row(xG=xg, npxG=xg)])

    assert _compare(tmp_path, _built(tmp_path, xg=0.3)) == [("2024-25", 1, 0, 0, 0)]


def test_no_vaastav_files_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no Understat player files"):
        understat_check.load_vaastav_player_matches(tmp_path / "vaastav")
