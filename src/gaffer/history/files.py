"""Reads the archives' CSV files with explicit column types."""

from collections.abc import Mapping

import polars as pl


def read_csv(
    text: str,
    label: str,
    dtypes: Mapping[str, pl.DataType],
    later_dtypes: Mapping[str, pl.DataType] | None = None,
    may_be_empty: frozenset[str] = frozenset(),
) -> pl.DataFrame:
    """The `dtypes` columns of a CSV file, plus any `later_dtypes` columns, which are null when the file lacks them.

    Raises
    ------
    ValueError
        If the file is empty, a `dtypes` column is missing, a cell doesn't parse as its column's type, or a cell outside
        `may_be_empty` is empty. `label` names the file in the message.
    """
    later = dict(later_dtypes or {})
    try:
        table = pl.read_csv(text.encode("utf-8"), schema_overrides={**dtypes, **later}, infer_schema=False)
    except (pl.exceptions.ComputeError, pl.exceptions.NoDataError) as exc:
        raise ValueError(f"{label}: {exc}") from exc
    missing = [column for column in dtypes if column not in table.columns]
    if missing:
        raise ValueError(f"{label}: missing columns {missing}")
    empty = [column for column in dtypes if column not in may_be_empty and table.get_column(column).has_nulls()]
    if empty:
        raise ValueError(f"{label}: empty cells in {empty}")
    absent = [pl.lit(None, dtype).alias(column) for column, dtype in later.items() if column not in table.columns]
    return table.with_columns(absent).select([*dtypes, *later])
