import polars as pl
import pytest

from gaffer.evaluation import splits
from gaffer.history.vaastav import SEASONS


def _seasons(*seasons: str) -> pl.DataFrame:
    return pl.DataFrame({"season": list(seasons), "prediction": [1.0] * len(seasons)})


def test_every_season_has_a_split() -> None:
    assert set(splits.SEASON_SPLITS) == set(SEASONS)


def test_the_splits_are_fixed() -> None:
    by_split = {
        split: sorted(season for season, role in splits.SEASON_SPLITS.items() if role == split)
        for split in set(splits.SEASON_SPLITS.values())
    }

    assert by_split == {
        "history": ["2016-17", "2017-18", "2018-19", "2019-20"],
        "train": ["2020-21", "2021-22", "2022-23"],
        "validate": ["2023-24"],
        "test": ["2024-25"],
        "holdout": ["2025-26"],
        "live": ["2026-27"],
    }


def test_with_split_adds_each_rows_split() -> None:
    table = splits.with_split(_seasons("2019-20", "2022-23", "2025-26"))

    assert table.select("season", "split").rows() == [
        ("2019-20", "history"),
        ("2022-23", "train"),
        ("2025-26", "holdout"),
    ]


def test_with_split_refuses_an_unknown_season() -> None:
    with pytest.raises(ValueError, match="no split for seasons \\['2027-28'\\]"):
        splits.with_split(_seasons("2024-25", "2027-28"))


def test_holdout_rows_are_refused_for_scoring() -> None:
    with pytest.raises(ValueError, match="2025-26 is the sealed holdout"):
        splits.scorable(_seasons("2024-25", "2025-26"))


def test_holdout_rows_can_be_scored_when_asked_for_explicitly() -> None:
    table = _seasons("2024-25", "2025-26")

    assert splits.scorable(table, include_holdout=True).equals(table)


def test_a_table_without_holdout_rows_is_scorable_as_it_is() -> None:
    table = _seasons("2023-24", "2024-25", "2026-27")

    assert splits.scorable(table).equals(table)


def test_without_holdout_drops_only_the_holdout_season() -> None:
    table = splits.without_holdout(_seasons("2024-25", "2025-26", "2026-27"))

    assert table.get_column("season").to_list() == ["2024-25", "2026-27"]
