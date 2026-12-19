from collections.abc import Sequence
from pathlib import Path

import polars as pl
import pytest

from gaffer.history import understat
from gaffer.history.vaastav import UNDERSTAT_SEASONS, VAASTAV_COMMIT, VAASTAV_REPOSITORY
from support.understat_files import (
    kaggle_game,
    kaggle_lineup,
    kaggle_shot,
    match_row,
    write_fpl_teams,
    write_kaggle_files,
    write_player_file,
)

_TEAMS = ["Arsenal", "Man City", "Spurs", "Wolves"]


def _build(tmp_path: Path) -> pl.DataFrame:
    return understat.build_understat_player_matches(tmp_path / "vaastav", tmp_path / "kaggle", tmp_path / "fpl")


def _setup(
    tmp_path: Path,
    *seasons: str,
    games: Sequence[dict] = (),
    lineups: Sequence[dict] = (),
    shots: Sequence[dict] = (),
) -> Path:
    """FPL team lists for `seasons`, every vaastav folder (empty) and its source.json, and the Kaggle files.

    Returns vaastav's Understat folder.
    """
    for season in seasons or ("2024-25",):
        write_fpl_teams(tmp_path / "fpl", season, _TEAMS)
    vaastav_dir = tmp_path / "vaastav"
    for folder in UNDERSTAT_SEASONS:
        (vaastav_dir / folder).mkdir(parents=True)
    (vaastav_dir / "source.json").write_text(f'{{"repository": "{VAASTAV_REPOSITORY}", "commit": "{VAASTAV_COMMIT}"}}')
    write_kaggle_files(tmp_path / "kaggle", list(games), list(lineups), list(shots))
    return vaastav_dir


def _write_another_vaastav_match(vaastav_dir: Path) -> None:
    """A vaastav player file for an unrelated 2024-25 match, since a build refuses an empty vaastav download."""
    row = match_row(99, date="2024-08-17", home="Arsenal", away="Tottenham")
    write_player_file(vaastav_dir, "2024-25", "Bukayo_Saka_7322.csv", [row])


def test_one_row_per_player_per_match_in_gaffers_names(tmp_path: Path) -> None:
    vaastav_dir = _setup(tmp_path)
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
    write_player_file(vaastav_dir, "2024-25", "Phil_Foden_6055.csv", [row])

    table = _build(tmp_path)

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
    game = kaggle_game(2, date="2018-08-18", home="Arsenal", away="Tottenham")
    vaastav_dir = _setup(
        tmp_path, "2018-19", "2024-25", games=[game], lineups=[kaggle_lineup(2, 751, "N&#039;Golo Kanté")]
    )
    row = match_row(1, date="2024-08-17", home="Arsenal", away="Tottenham")
    write_player_file(vaastav_dir, "2024-25", "Dara_O&#039;Shea_8756.csv", [row])

    assert sorted(_build(tmp_path).get_column("player_name")) == ["Dara O'Shea", "N'Golo Kanté"]


def test_matches_in_other_leagues_are_dropped(tmp_path: Path) -> None:
    serie_a = kaggle_game(3, date="2016-09-18", home="Roma", away="Sampdoria", league="Serie A")
    vaastav_dir = _setup(
        tmp_path, "2016-17", "2024-25", games=[serie_a], lineups=[kaggle_lineup(3, 1250, "Mohamed Salah")]
    )
    rows = [
        match_row(1, date="2016-09-18", home="Roma", away="Sampdoria"),
        match_row(2, date="2024-08-17", home="Arsenal", away="Tottenham"),
    ]
    write_player_file(vaastav_dir, "2024-25", "Mohamed_Salah_1250.csv", rows)

    assert _build(tmp_path).get_column("match_id").to_list() == [2]


def test_a_premier_league_match_against_a_team_missing_from_the_map_raises(tmp_path: Path) -> None:
    vaastav_dir = _setup(tmp_path)
    row = match_row(1, date="2024-08-17", home="Arsenal", away="Gunners FC")
    write_player_file(vaastav_dir, "2024-25", "Bukayo_Saka_7322.csv", [row])

    with pytest.raises(ValueError, match=r"2024-25: Premier League matches against unknown teams \['Gunners FC'\]"):
        _build(tmp_path)


def test_seasons_gaffer_does_not_know_are_dropped(tmp_path: Path) -> None:
    vaastav_dir = _setup(tmp_path)
    rows = [
        match_row(1, date="2015-08-08", home="Arsenal", away="Tottenham"),
        match_row(2, date="2024-08-17", home="Arsenal", away="Tottenham"),
    ]
    write_player_file(vaastav_dir, "2024-25", "Bukayo_Saka_7322.csv", rows)

    assert _build(tmp_path).get_column("season").to_list() == ["2024-25"]


def test_a_match_in_several_vaastav_folders_comes_from_the_latest(tmp_path: Path) -> None:
    vaastav_dir = _setup(tmp_path, "2021-22")
    for folder, xg in (("2021-22", 0.5), ("2023-24", 0.6), ("2022-23", 0.55)):
        row = match_row(1, date="2021-08-14", home="Arsenal", away="Tottenham", xG=xg, npxG=xg)
        write_player_file(vaastav_dir, folder, "Bukayo_Saka_7322.csv", [row])

    assert _build(tmp_path).select("match_id", "xg").rows() == [(1, 0.6)]


def test_kaggle_fills_matches_vaastav_lacks_with_non_penalty_stats_from_its_shots(tmp_path: Path) -> None:
    game = kaggle_game(9, date="2017-08-12", home="Arsenal", away="Tottenham")
    lineup = kaggle_lineup(9, 1250, "Mohamed Salah", goals=2, shots=3, xG=1.5)
    shots = [
        kaggle_shot(9, 1250, xg=0.76, situation="Penalty", result="Goal"),
        kaggle_shot(9, 1250, xg=0.5, situation="OpenPlay", result="Goal"),
        kaggle_shot(9, 1250, xg=0.24, situation="OpenPlay", result="MissedShots"),
    ]
    vaastav_dir = _setup(tmp_path, "2017-18", "2024-25", games=[game], lineups=[lineup], shots=shots)
    _write_another_vaastav_match(vaastav_dir)

    row = _build(tmp_path).filter(pl.col("match_id") == 9).row(0, named=True)

    assert (row["season"], row["understat_id"], row["goals"], row["npg"], row["source"]) == (
        "2017-18",
        1250,
        2,
        1,
        "kaggle",
    )
    assert row["npxg"] == pytest.approx(0.74)


def test_where_both_sources_have_a_match_vaastavs_row_is_kept(tmp_path: Path) -> None:
    game = kaggle_game(1, date="2024-08-17", home="Arsenal", away="Tottenham")
    vaastav_dir = _setup(tmp_path, games=[game], lineups=[kaggle_lineup(1, 7322, "Bukayo Saka")])
    write_player_file(
        vaastav_dir,
        "2024-25",
        "Bukayo_Saka_7322.csv",
        [match_row(1, date="2024-08-17", home="Arsenal", away="Tottenham")],
    )

    assert _build(tmp_path).select("match_id", "source").rows() == [(1, "vaastav")]


def test_sources_disagreeing_on_a_shared_match_raise(tmp_path: Path) -> None:
    game = kaggle_game(1, date="2024-08-17", home="Arsenal", away="Tottenham")
    lineup = kaggle_lineup(1, 7322, "Bukayo Saka", xG=0.3)
    vaastav_dir = _setup(
        tmp_path, games=[game], lineups=[lineup], shots=[kaggle_shot(1, 7322, xg=0.3, result="SavedShot")]
    )
    row = match_row(1, date="2024-08-17", home="Arsenal", away="Tottenham", xG=0.3, npxG=0.2)
    write_player_file(vaastav_dir, "2024-25", "Bukayo_Saka_7322.csv", [row])

    with pytest.raises(ValueError, match=r"Kaggle and vaastav disagree on 1 shared player-matches, in \['npxG'\]"):
        _build(tmp_path)


def test_build_understat_saves_the_table_with_its_sources(tmp_path: Path) -> None:
    vaastav_dir = _setup(tmp_path)
    write_player_file(
        vaastav_dir,
        "2024-25",
        "Bukayo_Saka_7322.csv",
        [match_row(1, date="2024-08-17", home="Arsenal", away="Tottenham")],
    )
    path = tmp_path / "player_matches.parquet"

    understat.build_understat(tmp_path / "vaastav", tmp_path / "kaggle", tmp_path / "fpl", path)

    assert understat.load_understat_player_matches(path).equals(_build(tmp_path))
    metadata = pl.read_parquet_metadata(path)
    assert {key: metadata[key] for key in ("vaastav_repository", "vaastav_commit", "kaggle_dataset")} == {
        "vaastav_repository": VAASTAV_REPOSITORY,
        "vaastav_commit": VAASTAV_COMMIT,
        "kaggle_dataset": understat.KAGGLE_DATASET,
    }
    assert "built_at" in metadata


def test_loading_before_building_raises_with_how_to_build(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="run `uv run build-understat`"):
        understat.load_understat_player_matches(tmp_path / "player_matches.parquet")


def test_a_missing_vaastav_folder_raises_with_how_to_fetch_it(tmp_path: Path) -> None:
    write_kaggle_files(tmp_path / "kaggle", [], [], [])

    with pytest.raises(FileNotFoundError, match="run `uv run fetch-understat-history`"):
        _build(tmp_path)


def test_a_missing_kaggle_file_raises_naming_the_dataset(tmp_path: Path) -> None:
    _write_another_vaastav_match(_setup(tmp_path))
    (tmp_path / "kaggle" / "lineup_stats.csv").unlink()

    with pytest.raises(FileNotFoundError, match=understat.KAGGLE_DATASET):
        _build(tmp_path)


def test_a_bad_cell_raises_naming_the_file(tmp_path: Path) -> None:
    vaastav_dir = _setup(tmp_path)
    row = match_row(1, date="2024-08-17", home="Arsenal", away="Tottenham", xG="lots")
    write_player_file(vaastav_dir, "2024-25", "Bukayo_Saka_7322.csv", [row])

    with pytest.raises(ValueError, match="2024-25/Bukayo_Saka_7322.csv"):
        _build(tmp_path)
