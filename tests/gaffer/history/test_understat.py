import datetime
from pathlib import Path

import polars as pl
import pytest

from gaffer.history import understat
from support.understat_files import (
    kaggle_game,
    kaggle_lineup,
    kaggle_shot,
    write_kaggle_files,
    write_xgtables_files,
    xgtables_appearance,
    xgtables_fixture,
    xgtables_shot,
)
from support.vaastav_files import match, write_season

_KAGGLE_GAME = kaggle_game(1, date="2016-08-13", home="Arsenal", away="Tottenham")
_KAGGLE_LINEUP = kaggle_lineup(1, 10, "Petr Cech")
_XGTABLES_FIXTURE = xgtables_fixture(2, date="2024-08-17", home="Arsenal", away="Tottenham")
_XGTABLES_APPEARANCE = xgtables_appearance(2, 20, "David Raya")


def _write_sources(tmp_path: Path) -> None:
    """One 2016-17 match from Kaggle and one 2024-25 match from xGTables, with one player in each."""
    write_kaggle_files(tmp_path / "kaggle", [_KAGGLE_GAME], [_KAGGLE_LINEUP])
    write_xgtables_files(tmp_path / "xgtables" / "2024", [_XGTABLES_FIXTURE], [_XGTABLES_APPEARANCE])


def _build(tmp_path: Path) -> pl.DataFrame:
    return understat.build_understat_player_matches(
        kaggle_dir=tmp_path / "kaggle", xgtables_dir=tmp_path / "xgtables", xgtables_seasons=("2024-25",)
    )


def test_an_xgtables_appearance_becomes_a_row_in_gaffers_names(tmp_path: Path) -> None:
    _write_sources(tmp_path)
    fixture = xgtables_fixture(
        26905, date="2025-04-05", home="Wolverhampton Wanderers", away="Manchester City", score="0-2"
    )
    appearance = xgtables_appearance(
        26905,
        6055,
        "Phil Foden",
        position="FW",
        minutes=78,
        goals=1,
        shots=3,
        key_passes=2,
        xg=0.89,
        xa=0.12,
        xg_chain=1.1,
        xg_buildup=0.2,
    )
    write_xgtables_files(tmp_path / "xgtables" / "2024", [fixture], [appearance])

    table = _build(tmp_path).filter(pl.col("source") == "xgtables")

    assert table.columns == understat.UNDERSTAT_PLAYER_MATCHES_SCHEMA
    assert table.row(0, named=True) == {
        "season": "2024-25",
        "date": datetime.date(2025, 4, 5),
        "match_id": 26905,
        "understat_id": 6055,
        "player_name": "Phil Foden",
        "home_team": "Wolves",
        "away_team": "Man City",
        "home_goals": 0,
        "away_goals": 2,
        "minutes": 78,
        "position": "FW",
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
        "source": "xgtables",
    }


def test_2016_17_comes_from_kaggle_and_later_seasons_from_xgtables(tmp_path: Path) -> None:
    _write_sources(tmp_path)

    assert _build(tmp_path).select("season", "match_id", "source").rows() == [
        ("2016-17", 1, "kaggle"),
        ("2024-25", 2, "xgtables"),
    ]


def test_kaggles_other_leagues_and_seasons_are_left_out(tmp_path: Path) -> None:
    _write_sources(tmp_path)
    games = [
        _KAGGLE_GAME,
        kaggle_game(3, date="2016-09-18", home="Roma", away="Sampdoria", league="Serie A"),
        kaggle_game(4, date="2017-08-12", home="Arsenal", away="Tottenham"),
    ]
    lineups = [_KAGGLE_LINEUP, kaggle_lineup(3, 1250, "Mohamed Salah"), kaggle_lineup(4, 10, "Petr Cech")]
    write_kaggle_files(tmp_path / "kaggle", games, lineups)

    assert _build(tmp_path).get_column("match_id").to_list() == [1, 2]


def test_non_penalty_stats_leave_out_kaggles_penalties(tmp_path: Path) -> None:
    _write_sources(tmp_path)
    shots = [
        kaggle_shot(1, 10, xg=0.76, situation="Penalty"),
        kaggle_shot(1, 10, xg=0.5),
        kaggle_shot(1, 10, xg=0.24, result="MissedShots"),
    ]
    lineup = kaggle_lineup(1, 10, "Petr Cech", goals=2, shots=3, xG=1.5)
    write_kaggle_files(tmp_path / "kaggle", [_KAGGLE_GAME], [lineup], shots)

    row = _build(tmp_path).row(0, named=True)

    assert (row["goals"], row["npg"]) == (2, 1)
    assert row["npxg"] == pytest.approx(0.74)


def test_a_missed_penalty_comes_off_npxg_but_not_npg(tmp_path: Path) -> None:
    _write_sources(tmp_path)
    shots = [xgtables_shot(2, 20, xg=0.76, situation="Penalty", result="SavedShot"), xgtables_shot(2, 20, xg=0.1)]
    appearance = xgtables_appearance(2, 20, "David Raya", goals=1, shots=2, xg=0.86)
    write_xgtables_files(tmp_path / "xgtables" / "2024", [_XGTABLES_FIXTURE], [appearance], shots)

    row = _build(tmp_path).row(1, named=True)

    assert row["npg"] == 1
    assert row["npxg"] == pytest.approx(0.1)


def test_an_apostrophe_saved_as_an_html_entity_is_restored(tmp_path: Path) -> None:
    _write_sources(tmp_path)
    write_kaggle_files(tmp_path / "kaggle", [_KAGGLE_GAME], [kaggle_lineup(1, 751, "N&#039;Golo Kanté")])

    assert _build(tmp_path).get_column("player_name").to_list() == ["N'Golo Kanté", "David Raya"]


def test_a_match_with_shots_but_no_xg_raises(tmp_path: Path) -> None:
    _write_sources(tmp_path)
    appearance = xgtables_appearance(2, 20, "David Raya", shots=3)
    write_xgtables_files(tmp_path / "xgtables" / "2024", [_XGTABLES_FIXTURE], [appearance])

    with pytest.raises(ValueError, match=r"2024-25: matches with shots but no xG: \[2\]"):
        _build(tmp_path)


def test_a_match_without_players_raises(tmp_path: Path) -> None:
    _write_sources(tmp_path)
    empty = xgtables_fixture(5, date="2024-08-24", home="Tottenham", away="Arsenal")
    write_xgtables_files(tmp_path / "xgtables" / "2024", [_XGTABLES_FIXTURE, empty], [_XGTABLES_APPEARANCE])

    with pytest.raises(ValueError, match=r"2024-25: matches with no players: \[5\]"):
        _build(tmp_path)


def test_a_season_without_matches_raises(tmp_path: Path) -> None:
    _write_sources(tmp_path)
    write_xgtables_files(tmp_path / "xgtables" / "2024", [], [])

    with pytest.raises(ValueError, match="2024-25: no matches"):
        _build(tmp_path)


def test_a_player_twice_in_a_match_raises(tmp_path: Path) -> None:
    _write_sources(tmp_path)
    again = xgtables_appearance(2, 20, "David Raya", minutes=45)
    write_xgtables_files(tmp_path / "xgtables" / "2024", [_XGTABLES_FIXTURE], [_XGTABLES_APPEARANCE, again])

    with pytest.raises(ValueError, match=r"2024-25: players twice in a match: \['David Raya'\]"):
        _build(tmp_path)


def test_a_team_missing_from_the_map_raises(tmp_path: Path) -> None:
    _write_sources(tmp_path)
    fixture = xgtables_fixture(2, date="2024-08-17", home="Arsenal", away="Gunners FC")
    write_xgtables_files(tmp_path / "xgtables" / "2024", [fixture], [_XGTABLES_APPEARANCE])

    with pytest.raises(ValueError, match=r"2024-25: unknown teams \['Gunners FC'\]"):
        _build(tmp_path)


def test_a_missing_kaggle_file_raises_naming_the_dataset(tmp_path: Path) -> None:
    _write_sources(tmp_path)
    (tmp_path / "kaggle" / "lineup_stats.csv").unlink()

    with pytest.raises(FileNotFoundError, match=understat.KAGGLE_URL):
        _build(tmp_path)


def test_a_missing_xgtables_file_raises_with_its_address(tmp_path: Path) -> None:
    _write_sources(tmp_path)
    (tmp_path / "xgtables" / "2024" / "shots.csv").unlink()

    with pytest.raises(FileNotFoundError, match=f"{understat.XGTABLES_URL}/2024/shots.csv"):
        _build(tmp_path)


def test_an_empty_file_raises_naming_it(tmp_path: Path) -> None:
    _write_sources(tmp_path)
    (tmp_path / "xgtables" / "2024" / "shots.csv").write_text("")

    with pytest.raises(ValueError, match="2024/shots.csv"):
        _build(tmp_path)


def test_a_bad_cell_raises_naming_the_file(tmp_path: Path) -> None:
    _write_sources(tmp_path)
    appearance = xgtables_appearance(2, 20, "David Raya", xg="lots")
    write_xgtables_files(tmp_path / "xgtables" / "2024", [_XGTABLES_FIXTURE], [appearance])

    with pytest.raises(ValueError, match="2024/appearances.csv"):
        _build(tmp_path)


def _write_fpl_seasons(tmp_path: Path, *, raya: tuple[str, str, str] = ("David", "Raya", "Raya")) -> None:
    """FPL's history for the matches in `_write_matchable_sources`, with the codes 1001 for Cech and 1002 for Raya."""
    for season, element, name in (("2016-17", 1, ("Petr", "Cech", "Cech")), ("2024-25", 2, raya)):
        rows = match(5, 1, home=(1, element), away=(2, 3), minutes=90)
        write_season(tmp_path / "fpl", season, rows, names={element: name})


def _write_matchable_sources(tmp_path: Path) -> None:
    """One Arsenal v Burnley match in each archive, with Cech in Kaggle's and Raya in xGTables'."""
    game = kaggle_game(1, date="2016-08-13", home="Arsenal", away="Burnley")
    write_kaggle_files(tmp_path / "kaggle", [game], [_KAGGLE_LINEUP])
    fixture = xgtables_fixture(2, date="2024-08-17", home="Arsenal", away="Burnley")
    write_xgtables_files(tmp_path / "xgtables" / "2024", [fixture], [_XGTABLES_APPEARANCE])


def _build_and_save(tmp_path: Path) -> Path:
    return understat.build_understat(
        kaggle_dir=tmp_path / "kaggle",
        xgtables_dir=tmp_path / "xgtables",
        history_dir=tmp_path / "fpl",
        path=tmp_path / "player_matches.parquet",
        xgtables_seasons=("2024-25",),
    )


def test_build_understat_saves_the_table_matched_to_fpl(tmp_path: Path) -> None:
    _write_matchable_sources(tmp_path)
    _write_fpl_seasons(tmp_path)

    table = understat.load_understat_player_matches(_build_and_save(tmp_path))

    assert table.drop("fixture_id", "code").equals(_build(tmp_path))
    assert table.select("season", "fixture_id", "code", "player_name").rows() == [
        ("2016-17", 5, 1001, "Petr Cech"),
        ("2024-25", 5, 1002, "David Raya"),
    ]


def test_build_understat_records_its_sources_in_the_file(tmp_path: Path) -> None:
    _write_matchable_sources(tmp_path)
    _write_fpl_seasons(tmp_path)

    metadata = pl.read_parquet_metadata(_build_and_save(tmp_path))

    assert metadata["kaggle_url"] == understat.KAGGLE_URL
    assert metadata["xgtables_url"] == understat.XGTABLES_URL
    assert "built_at" in metadata


def test_build_understat_saves_nothing_if_a_player_cannot_be_matched(tmp_path: Path) -> None:
    _write_matchable_sources(tmp_path)
    _write_fpl_seasons(tmp_path, raya=("Aaron", "Ramsdale", "Ramsdale"))

    with pytest.raises(ValueError, match="20 David Raya"):
        _build_and_save(tmp_path)

    assert not (tmp_path / "player_matches.parquet").exists()


def test_loading_before_building_raises_with_how_to_build(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="run `uv run build-understat`"):
        understat.load_understat_player_matches(tmp_path / "player_matches.parquet")
