"""Checks the built Understat table against vaastav's copy, a third archive that the build doesn't use.

Run it with `uv run python -m gaffer.history.understat_check`. It reads `data/{season}/understat/`
from vaastav's repository at VAASTAV_COMMIT, saved as `data/historical/understat/vaastav/{season}/`.

Each `{Name}_{understat_id}.csv` there is one player's whole Understat career, in every league.
vaastav has them for players still around in 2021-22 or later, up to April 2025.
"""

import logging
from pathlib import Path

import polars as pl

from gaffer.config import UNDERSTAT_VAASTAV_DIR
from gaffer.history.files import read_csv
from gaffer.history.understat import load_understat_player_matches, matches_with_shots_but_no_xg

logger = logging.getLogger(__name__)

_DTYPES: dict[str, pl.DataType] = {
    "id": pl.Int64(),
    "time": pl.Int64(),
    "goals": pl.Int64(),
    "assists": pl.Int64(),
    "shots": pl.Int64(),
    "key_passes": pl.Int64(),
    "npg": pl.Int64(),
    "xG": pl.Float64(),
    "npxG": pl.Float64(),
    "xA": pl.Float64(),
    "xGChain": pl.Float64(),
    "xGBuildup": pl.Float64(),
}
_RENAMES = {
    "id": "match_id",
    "time": "minutes",
    "xG": "xg",
    "npxG": "npxg",
    "xA": "xa",
    "xGChain": "xg_chain",
    "xGBuildup": "xg_buildup",
}
_KEY = ["understat_id", "match_id"]
_COUNTS = ["minutes", "goals", "assists", "shots", "key_passes", "npg"]
_EXPECTED = ["xg", "npxg", "xa", "xg_chain", "xg_buildup"]
# The copies round their expected stats differently, by up to 0.00001.
_TOLERANCE = 1e-4


def load_vaastav_player_matches(vaastav_dir: Path = UNDERSTAT_VAASTAV_DIR) -> pl.DataFrame:
    """Every player's matches in every league, from the latest folder where a match is in several."""
    frames = []
    for path in sorted(vaastav_dir.glob("*/*.csv")):
        rows = read_csv(path.read_text(encoding="utf-8"), label=f"{path.parent.name}/{path.name}", dtypes=_DTYPES)
        understat_id = int(path.stem.rpartition("_")[2])
        frames.append(rows.with_columns(pl.lit(understat_id, pl.Int64).alias("understat_id")))
    if not frames:
        raise FileNotFoundError(f"no Understat player files in {vaastav_dir}")
    return pl.concat(frames).rename(_RENAMES).unique(_KEY, keep="last", maintain_order=True)


def compare_with_vaastav(built: pl.DataFrame, vaastav: pl.DataFrame) -> pl.DataFrame:
    """Per season, how many of vaastav's player-matches agree with `built`, for the matches in `built`.

    `compared` rows are in both, and `differing` ones disagree on a stat. `missing` rows are only in
    vaastav. `unscored` rows aren't compared: vaastav copied their match before it had any xG.
    """
    seasons = built.select("match_id", "season").unique()
    differs = pl.any_horizontal(
        *(pl.col(column) != pl.col(f"{column}_built") for column in _COUNTS),
        *((pl.col(column) - pl.col(f"{column}_built")).abs() > _TOLERANCE for column in _EXPECTED),
    )
    unscored = pl.col("match_id").is_in(matches_with_shots_but_no_xg(vaastav.join(seasons, on="match_id")))
    in_built = pl.col("minutes_built").is_not_null()
    return (
        vaastav.join(seasons, on="match_id")
        .join(built.select(_KEY + _COUNTS + _EXPECTED), on=_KEY, how="left", suffix="_built")
        .group_by("season")
        .agg(
            (in_built & ~unscored).sum().alias("compared"),
            (in_built & ~unscored & differs).sum().alias("differing"),
            (~in_built & ~unscored).sum().alias("missing"),
            unscored.sum().alias("unscored"),
        )
        .sort("season")
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    comparison = compare_with_vaastav(load_understat_player_matches(), load_vaastav_player_matches())
    logger.info(comparison)
    if comparison.select(pl.sum_horizontal("differing", "missing").sum()).item() > 0:
        raise SystemExit("vaastav's copy disagrees with the built table")


if __name__ == "__main__":
    main()
