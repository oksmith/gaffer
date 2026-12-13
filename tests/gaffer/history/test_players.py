from pathlib import Path

import polars as pl
import pytest

from gaffer.history import players
from support.vaastav_files import match, write_season


def _load(history_dir: Path, *seasons: str) -> pl.DataFrame:
    return players.load_player_seasons(history_dir, seasons=seasons)


def test_one_row_per_player_with_names_and_position(tmp_path: Path) -> None:
    names = {10: ("Martin", "Ødegaard", "Ødegaard"), 20: ("Jhon", "Durán", "Duran")}
    write_season(tmp_path, "2024-25", match(1, 1, home=(1, 10), away=(2, 20)), element_types={20: 4}, names=names)

    table = _load(tmp_path, "2024-25").sort("element")

    assert table.columns == players.PLAYER_SEASONS_SCHEMA
    assert table.rows() == [
        ("2024-25", 1010, 10, "Martin", "Ødegaard", "Ødegaard", "MID"),
        ("2024-25", 1020, 20, "Jhon", "Durán", "Duran", "FWD"),
    ]


def test_players_who_never_played_are_kept(tmp_path: Path) -> None:
    write_season(tmp_path, "2024-25", match(1, 1, home=(1, 10), away=(2, 20)), element_types={30: 1})

    assert _load(tmp_path, "2024-25").get_column("element").sort().to_list() == [10, 20, 30]


def test_assistant_managers_are_left_out(tmp_path: Path) -> None:
    write_season(tmp_path, "2024-25", match(1, 1, home=(1, 10), away=(2, 20)), element_types={30: 5})

    assert _load(tmp_path, "2024-25").get_column("element").sort().to_list() == [10, 20]


def test_an_unknown_element_type_raises(tmp_path: Path) -> None:
    write_season(tmp_path, "2024-25", match(1, 1, home=(1, 10), away=(2, 20)), element_types={20: 7})

    with pytest.raises(ValueError, match=r"2024-25: unknown element_type 7"):
        _load(tmp_path, "2024-25")


def test_seasons_are_stacked_into_one_table(tmp_path: Path) -> None:
    for season in ("2023-24", "2024-25"):
        write_season(tmp_path, season, match(1, 1, home=(1, 10), away=(2, 20)))

    table = _load(tmp_path, "2023-24", "2024-25")

    assert table.group_by("season").len().sort("season").rows() == [("2023-24", 2), ("2024-25", 2)]


def test_no_seasons_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no seasons given"):
        _load(tmp_path)


def test_an_unknown_season_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown season '2014-15'"):
        _load(tmp_path, "2014-15")


def test_the_builder_refuses_players_without_their_schema() -> None:
    without_names = pl.DataFrame({"id": [10], "code": [1010], "element_type": [3], "web_name": ["Web 10"]})

    with pytest.raises(ValueError, match="2024-25: players has schema"):
        players.build_player_seasons("2024-25", without_names)
