"""Checks that vaastav's copy of the live season still matches our own `fetch-data` snapshot."""

import logging
from pathlib import Path

import polars as pl

from gaffer.config import FPL_HISTORY_DIR, RAW_DIR
from gaffer.history.fixtures import load_player_fixtures
from gaffer.history.live import load_live_player_fixtures, load_live_season

logger = logging.getLogger(__name__)

_KEYS = ["season", "gameweek", "fixture_id", "code"]
_EXACT_COLUMNS = ["minutes", "goals_scored", "assists", "bonus", "total_points"]
# FPL's Opta xG is published to 2 decimal places, so a difference under 0.01 is rounding.
_XG_COLUMNS = ["opta_xg", "opta_xa"]
_XG_TOLERANCE = 0.01
# FPL revises bonus after a gameweek, which moves total points by the same amount. That's FPL
# correcting itself, not drift between the sources.
_BONUS_REVISION_COLUMNS = ["bonus", "total_points"]
_FAILING_KINDS = ["mismatch", "only in vaastav", "only in live"]

_DRIFT_DTYPES = pl.Schema(
    {
        "season": pl.String(),
        "gameweek": pl.Int64(),
        "fixture_id": pl.Int64(),
        "code": pl.Int64(),
        "web_name": pl.String(),
        "column": pl.String(),
        "vaastav": pl.Float64(),
        "live": pl.Float64(),
        "kind": pl.String(),
    }
)
DRIFT_SCHEMA = list(_DRIFT_DTYPES)


def find_drift(vaastav: pl.DataFrame, live: pl.DataFrame) -> pl.DataFrame:
    """Every difference between two per-fixture tables of one season, on the gameweeks both have.

    One row per differing stat, with its `kind`: "mismatch", "bonus revision" (only bonus and
    points moved, by the same amount), or, with no stat, "only in vaastav" / "only in live".
    """
    vaastav_seasons = sorted(set(vaastav.get_column("season")))
    live_seasons = sorted(set(live.get_column("season")))
    if vaastav_seasons != live_seasons:
        raise ValueError(f"vaastav has seasons {vaastav_seasons}, live has {live_seasons}; compare one season")

    shared = sorted(set(vaastav.get_column("gameweek")) & set(live.get_column("gameweek")))
    if shared:
        logger.info(f"comparing {vaastav_seasons[0]} gameweeks {shared[0]}-{shared[-1]}")
    columns = [*_KEYS, "web_name", *_EXACT_COLUMNS, *_XG_COLUMNS]
    vaastav = vaastav.filter(pl.col("gameweek").is_in(shared)).select(columns)
    live = live.filter(pl.col("gameweek").is_in(shared)).select(columns)

    coverage = [
        vaastav.join(live, on=_KEYS, how="anti").with_columns(pl.lit("only in vaastav").alias("kind")),
        live.join(vaastav, on=_KEYS, how="anti").with_columns(pl.lit("only in live").alias("kind")),
    ]
    both = vaastav.join(live.drop("web_name"), on=_KEYS, suffix="_live")
    differences = []
    for column in [*_EXACT_COLUMNS, *_XG_COLUMNS]:
        old, new = pl.col(column).cast(pl.Float64), pl.col(f"{column}_live").cast(pl.Float64)
        if column in _XG_COLUMNS:
            differs = ((old - new).abs() > _XG_TOLERANCE).fill_null(False) | (old.is_null() != new.is_null())
        else:
            differs = old.ne_missing(new)
        differences.append(
            both.filter(differs).select(
                *_KEYS, "web_name", pl.lit(column).alias("column"), old.alias("vaastav"), new.alias("live")
            )
        )
    changed = pl.concat(differences)

    change = pl.col("live") - pl.col("vaastav")
    revisions = changed.group_by(_KEYS).agg(
        (
            (pl.len() == len(_BONUS_REVISION_COLUMNS))
            & pl.col("column").is_in(_BONUS_REVISION_COLUMNS).all()
            & (
                change.filter(pl.col("column") == "bonus").first()
                == change.filter(pl.col("column") == "total_points").first()
            )
        ).alias("is_bonus_revision")
    )
    kinds = pl.when(pl.col("is_bonus_revision")).then(pl.lit("bonus revision")).otherwise(pl.lit("mismatch"))
    changed = changed.join(revisions, on=_KEYS).with_columns(kinds.alias("kind"))

    report = pl.concat(
        [
            *(
                table.select(*_KEYS, "web_name", "kind").with_columns(
                    pl.lit(None, pl.String).alias("column"),
                    pl.lit(None, pl.Float64).alias("vaastav"),
                    pl.lit(None, pl.Float64).alias("live"),
                )
                for table in coverage
            ),
            changed,
        ],
        how="diagonal",
    )
    return report.select(DRIFT_SCHEMA).cast(_DRIFT_DTYPES).sort(*_KEYS, "column")


def check_drift(history_dir: Path = FPL_HISTORY_DIR, raw_dir: Path = RAW_DIR) -> pl.DataFrame:
    """Every difference between vaastav's copy of the live season and `fetch-data`'s snapshot (see `find_drift`)."""
    season = load_live_season(raw_dir)
    return find_drift(load_player_fixtures(history_dir, (season,)), load_live_player_fixtures(raw_dir))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    report = check_drift()
    shown = report.with_columns(pl.col("vaastav", "live").cast(pl.String).fill_null("missing"))
    for (season, gameweek, fixture_id, code, web_name, kind), changes in shown.group_by(
        *_KEYS, "web_name", "kind", maintain_order=True
    ):
        message = f"{season} GW{gameweek} fixture {fixture_id}, {web_name} (code {code}): {kind}"
        stats = [
            f"{column} {old} -> {new}" for column, old, new in changes.select("column", "vaastav", "live").iter_rows()
        ]
        if changes.get_column("column").is_not_null().any():
            message += ": " + ", ".join(stats)
        logger.info(message)
    failing = report.filter(pl.col("kind").is_in(_FAILING_KINDS))
    revised = report.filter(pl.col("kind") == "bonus revision")
    logger.info(
        f"{failing.select(_KEYS).n_unique()} player-fixtures drifted, "
        f"{revised.select(_KEYS).n_unique()} more had a bonus revision"
    )
    if not failing.is_empty():
        raise SystemExit(1)
