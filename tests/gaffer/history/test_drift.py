from pathlib import Path

import polars as pl
import pytest

from gaffer.history import drift
from support.live_files import arsenal_v_burnley, write_snapshot
from support.vaastav_files import match, write_season

_SEASON = "2026-27"
# vaastav test files only get xG columns when written with them, and the live snapshot always has them.
_ZERO_XG = {"expected_goals": "0.00", "expected_assists": "0.00"}


def _fixtures(rows: list[dict]) -> pl.DataFrame:
    """A per-fixture table with only the columns the drift check reads."""
    defaults: dict[str, object] = {
        "season": _SEASON,
        "gameweek": 1,
        "fixture_id": 1,
        "code": 1010,
        "web_name": "Saka",
        "minutes": 90,
        "goals_scored": 0,
        "assists": 0,
        "bonus": 0,
        "total_points": 2,
        "opta_xg": 0.1,
        "opta_xa": 0.2,
    }
    return pl.DataFrame([defaults | row for row in rows])


def _drift(vaastav_rows: list[dict], live_rows: list[dict]) -> list[tuple]:
    report = drift.find_drift(_fixtures(vaastav_rows), _fixtures(live_rows))
    return report.select("code", "column", "vaastav", "live", "kind").rows()


def test_identical_tables_have_no_drift() -> None:
    assert _drift([{}], [{}]) == []


def test_the_report_has_its_schema() -> None:
    report = drift.find_drift(_fixtures([{}]), _fixtures([{"minutes": 45}]))

    assert report.columns == drift.DRIFT_SCHEMA


def test_a_changed_stat_is_a_mismatch() -> None:
    assert _drift([{}], [{"minutes": 85}]) == [(1010, "minutes", 90.0, 85.0, "mismatch")]


def test_bonus_and_points_moving_together_is_a_bonus_revision() -> None:
    assert _drift([{}], [{"bonus": 1, "total_points": 3}]) == [
        (1010, "bonus", 0.0, 1.0, "bonus revision"),
        (1010, "total_points", 2.0, 3.0, "bonus revision"),
    ]


def test_points_moving_by_more_than_the_bonus_is_a_mismatch() -> None:
    assert _drift([{}], [{"bonus": 1, "total_points": 5}]) == [
        (1010, "bonus", 0.0, 1.0, "mismatch"),
        (1010, "total_points", 2.0, 5.0, "mismatch"),
    ]


def test_a_bonus_change_alongside_another_stat_is_a_mismatch() -> None:
    kinds = {row[-1] for row in _drift([{}], [{"bonus": 1, "total_points": 3, "minutes": 80}])}

    assert kinds == {"mismatch"}


def test_xg_may_differ_by_up_to_a_hundredth() -> None:
    assert _drift([{}], [{"opta_xg": 0.105}]) == []
    assert _drift([{}], [{"opta_xa": 0.23}]) == [(1010, "opta_xa", 0.2, 0.23, "mismatch")]


def test_a_stat_missing_from_one_source_is_a_mismatch() -> None:
    assert _drift([{}], [{"opta_xg": None}]) == [(1010, "opta_xg", 0.1, None, "mismatch")]


def test_a_player_fixture_in_only_one_source_is_named() -> None:
    assert _drift([{}, {"code": 2020}], [{}, {"code": 3030}]) == [
        (2020, None, None, None, "only in vaastav"),
        (3030, None, None, None, "only in live"),
    ]


def test_only_gameweeks_both_sources_have_are_compared() -> None:
    assert _drift([{}], [{}, {"gameweek": 2, "fixture_id": 2}]) == []


def test_tables_from_different_seasons_raise() -> None:
    with pytest.raises(ValueError, match="vaastav has seasons \\['2025-26'\\], live has \\['2026-27'\\]"):
        drift.find_drift(_fixtures([{"season": "2025-26"}]), _fixtures([{}]))


def test_check_drift_compares_vaastavs_copy_of_the_live_season_with_the_snapshot(tmp_path: Path) -> None:
    write_season(tmp_path / "history", _SEASON, match(1, 1, home=(1, 10), away=(2, 20), total_points=2, **_ZERO_XG))
    write_snapshot(tmp_path / "raw", arsenal_v_burnley(1, 1, total_points=2) + arsenal_v_burnley(2, 2))

    assert drift.check_drift(tmp_path / "history", tmp_path / "raw").is_empty()


def test_check_drift_finds_a_revision_in_the_snapshot(tmp_path: Path) -> None:
    write_season(tmp_path / "history", _SEASON, match(1, 1, home=(1, 10), away=(2, 20), total_points=2, **_ZERO_XG))
    write_snapshot(tmp_path / "raw", arsenal_v_burnley(1, 1, total_points=3, bonus=1))

    report = drift.check_drift(tmp_path / "history", tmp_path / "raw")

    assert report.get_column("kind").unique().to_list() == ["bonus revision"]
    assert report.get_column("code").unique().sort().to_list() == [1010, 1020]
