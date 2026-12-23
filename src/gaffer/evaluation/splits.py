"""The fixed season splits every experiment shares, and the guard that keeps the holdout sealed.

The splits never change: experiments on different splits can't be compared. A model is fitted
on train, chosen on validate, and compared across versions on test. The holdout is scored once
per model family, for final reporting. History seasons are never fitted or scored, but features
may look back into them. The live season is the one being played.
"""

import polars as pl

TRAIN = "train"
VALIDATE = "validate"
TEST = "test"
HOLDOUT = "holdout"
SEASON_SPLITS: dict[str, str] = {
    "2016-17": "history",
    "2017-18": "history",
    "2018-19": "history",
    "2019-20": "history",
    "2020-21": TRAIN,
    "2021-22": TRAIN,
    "2022-23": TRAIN,
    "2023-24": VALIDATE,
    "2024-25": TEST,
    "2025-26": HOLDOUT,
    "2026-27": "live",
}
_HOLDOUT_SEASONS = [season for season, split in SEASON_SPLITS.items() if split == HOLDOUT]


def with_split(table: pl.DataFrame) -> pl.DataFrame:
    """`table` with a `split` column, from its `season`.

    Raises
    ------
    ValueError
        If a season has no split.
    """
    unknown = sorted(set(table.get_column("season")) - set(SEASON_SPLITS))
    if unknown:
        raise ValueError(f"no split for seasons {unknown}; add them to SEASON_SPLITS")
    return table.with_columns(pl.col("season").replace_strict(SEASON_SPLITS, return_dtype=pl.String).alias("split"))


def scorable(table: pl.DataFrame, *, include_holdout: bool = False) -> pl.DataFrame:
    """`table` unchanged, once it's safe to score: it has no holdout rows, or they were asked for.

    Every evaluation passes its predictions through this before computing a metric.

    Raises
    ------
    ValueError
        If `table` has holdout rows and `include_holdout` isn't set.
    """
    if not include_holdout and table.get_column("season").is_in(_HOLDOUT_SEASONS).any():
        raise ValueError(
            f"{', '.join(_HOLDOUT_SEASONS)} is the sealed holdout; drop it with without_holdout(), "
            "or pass include_holdout=True for a final report"
        )
    return table


def without_holdout(table: pl.DataFrame) -> pl.DataFrame:
    """`table` without its holdout rows."""
    return table.filter(~pl.col("season").is_in(_HOLDOUT_SEASONS))
