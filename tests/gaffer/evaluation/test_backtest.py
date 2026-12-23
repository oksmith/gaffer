from collections.abc import Callable

import polars as pl
import polars.selectors as cs
import pytest

from gaffer.evaluation import backtest
from gaffer.history.gameweeks import TARGET_HORIZONS
from gaffer.predictors.predictor import Predictor
from support.schedules import schedule_from_counts

_TRAIN = "2022-23"
_VALIDATE = "2023-24"
_KEYS = ["season", "gameweek", "code"]


def _gameweeks(rows: list[tuple[str, int, int, int, int]]) -> pl.DataFrame:
    """Per-gameweek rows from (season, gameweek, code, fixture_count, total_points), with made-up targets."""
    schema = {"season": pl.String, "gameweek": pl.Int64, "code": pl.Int64, "fixture_count": pl.Int64}
    table = pl.DataFrame(rows, schema=schema | {"total_points": pl.Int64}, orient="row")
    return table.with_columns(
        **{f"points_next_{horizon}": pl.col("gameweek") * 100 + horizon for horizon in TARGET_HORIZONS}
    )


# Player 1 has a double in GW3, player 2 a blank in GW2, player 3 joins in GW3.
_GAMEWEEKS = _gameweeks(
    [
        (_TRAIN, 1, 1, 1, 6),
        (_TRAIN, 2, 1, 1, 2),
        (_TRAIN, 3, 1, 2, 9),
        (_TRAIN, 4, 1, 1, 3),
        (_TRAIN, 1, 2, 1, 1),
        (_TRAIN, 2, 2, 0, 0),
        (_TRAIN, 3, 2, 1, 8),
        (_TRAIN, 4, 2, 1, 2),
        (_TRAIN, 3, 3, 1, 5),
        (_TRAIN, 4, 3, 1, 7),
        (_VALIDATE, 1, 1, 1, 4),
        (_VALIDATE, 2, 1, 1, 1),
        (_VALIDATE, 1, 2, 1, 2),
        (_VALIDATE, 2, 2, 1, 3),
    ]
)
_SCHEDULE = schedule_from_counts(_GAMEWEEKS)


def _points_so_far(history: pl.DataFrame, upcoming: pl.DataFrame) -> pl.DataFrame:
    """`upcoming` with the points each player had scored that season before the gameweek."""
    earlier = upcoming.select(_KEYS).join(
        history.select("season", "code", pl.col("gameweek").alias("earlier"), "total_points"), on=["season", "code"]
    )
    so_far = earlier.filter(pl.col("earlier") < pl.col("gameweek")).group_by(_KEYS).agg(pl.col("total_points").sum())
    return upcoming.join(so_far.rename({"total_points": "so_far"}), on=_KEYS, how="left")


class _CountFixtures:
    """Predicts each horizon's fixture count, and records the rows it was given."""

    def __init__(self) -> None:
        self.fitted_on: list[pl.DataFrame] = []
        self.predicted_on: list[pl.DataFrame] = []

    def fit(self, rows: pl.DataFrame) -> None:
        self.fitted_on.append(rows)

    def predict(self, rows: pl.DataFrame) -> pl.DataFrame:
        self.predicted_on.append(rows)
        return rows.unpivot(index=_KEYS, on=cs.starts_with("fixtures_next_"), value_name="prediction").select(
            *_KEYS, pl.col("variable").str.extract(r"(\d+)$").cast(pl.Int64).alias("horizon"), "prediction"
        )


def _run(
    model: _CountFixtures,
    build_features: Callable[[pl.DataFrame, pl.DataFrame], pl.DataFrame] = _points_so_far,
    *,
    gameweeks: pl.DataFrame = _GAMEWEEKS,
    schedule: pl.DataFrame = _SCHEDULE,
) -> pl.DataFrame:
    predictor = Predictor(build_features=build_features, create_model=lambda: model)
    return backtest.run_backtest(gameweeks, predictor, schedule=schedule, name="test")


def test_every_player_at_every_gameweek_gets_each_horizon() -> None:
    predictions = _run(_CountFixtures())

    assert predictions.columns == backtest.PREDICTIONS_SCHEMA
    assert predictions.height == _GAMEWEEKS.height * len(TARGET_HORIZONS)
    assert predictions.get_column("predictor").unique().to_list() == ["test"]


def test_the_model_is_fitted_once_on_the_train_seasons_with_their_targets() -> None:
    model = _CountFixtures()
    _run(model)

    (rows,) = model.fitted_on
    assert rows.get_column("season").unique().to_list() == [_TRAIN]
    assert rows.height == _GAMEWEEKS.filter(pl.col("season") == _TRAIN).height
    row = rows.filter(pl.col("gameweek") == 2, pl.col("code") == 1)
    assert row.select("so_far", "points_next_1", "points_next_3", "points_next_5").row(0) == (6, 201, 203, 205)


def test_the_model_predicts_from_rows_without_targets() -> None:
    model = _CountFixtures()
    _run(model)

    (rows,) = model.predicted_on
    assert rows.columns == [*backtest.UPCOMING_SCHEMA, "so_far"]


def test_features_are_built_without_the_targets_in_their_history() -> None:
    # A gameweek's points_next_5 holds the next four gameweeks' points, so an earlier row would give them away.
    seen: list[pl.DataFrame] = []

    def recording(history: pl.DataFrame, upcoming: pl.DataFrame) -> pl.DataFrame:
        seen.append(history)
        return upcoming

    _run(_CountFixtures(), recording)

    assert seen[0].columns == ["season", "gameweek", "code", "fixture_count", "total_points"]


def test_upcoming_counts_doubles_blanks_and_runs_out_at_the_seasons_end() -> None:
    model = _CountFixtures()
    _run(model)

    gameweek_one = model.predicted_on[0].filter(pl.col("season") == _TRAIN, pl.col("gameweek") == 1)
    assert gameweek_one.sort("code").select("code", "fixtures_next_1", "fixtures_next_3", "fixtures_next_5").rows() == [
        (1, 1, 4, None),
        (2, 1, 2, None),
    ]


def test_upcoming_counts_come_from_the_schedule() -> None:
    # The schedule gives player 1 a double in validate's GW2, which the per-gameweek rows don't have.
    schedule = pl.concat([_SCHEDULE, pl.DataFrame([(_VALIDATE, 2, 1, None)], schema=_SCHEDULE.schema, orient="row")])

    predictions = _run(_CountFixtures(), schedule=schedule)

    row = predictions.filter(
        pl.col("season") == _VALIDATE, pl.col("gameweek") == 2, pl.col("code") == 1, pl.col("horizon") == 1
    )
    assert row.get_column("prediction").to_list() == [2]


def test_the_actual_is_the_matching_target() -> None:
    predictions = _run(_CountFixtures())

    row = predictions.filter(pl.col("season") == _TRAIN, pl.col("gameweek") == 2, pl.col("code") == 1)
    assert row.sort("horizon").select("horizon", "actual").rows() == [(1, 201), (3, 203), (5, 205)]


def test_the_actual_is_null_past_the_seasons_end() -> None:
    gameweeks = _GAMEWEEKS.with_columns(pl.lit(None, pl.Int64).alias("points_next_5"))

    predictions = _run(_CountFixtures(), gameweeks=gameweeks)

    assert predictions.filter(pl.col("horizon") == 5).get_column("actual").null_count() == _GAMEWEEKS.height


def test_no_gameweeks_gives_an_empty_table_with_the_schema() -> None:
    predictions = _run(_CountFixtures(), gameweeks=_GAMEWEEKS.clear(), schedule=_SCHEDULE.clear())

    assert predictions.is_empty()
    assert predictions.columns == backtest.PREDICTIONS_SCHEMA


def test_features_that_drop_a_player_raise() -> None:
    def drops_player_two(_history: pl.DataFrame, upcoming: pl.DataFrame) -> pl.DataFrame:
        return upcoming.filter(pl.col("code") != 2)

    with pytest.raises(ValueError, match="build_features must return `upcoming`'s rows with columns added"):
        _run(_CountFixtures(), drops_player_two)


def test_a_backtest_refuses_features_that_see_the_gameweek_they_are_for() -> None:
    def this_gameweeks_points(history: pl.DataFrame, upcoming: pl.DataFrame) -> pl.DataFrame:
        return upcoming.join(history.select(*_KEYS, "total_points"), on=_KEYS, how="left")

    with pytest.raises(ValueError, match="features leak: 2022-23 GW2"):
        _run(_CountFixtures(), this_gameweeks_points)


def test_features_from_earlier_gameweeks_do_not_leak() -> None:
    upcoming = backtest.summarise_upcoming_fixtures(_SCHEDULE, _GAMEWEEKS)

    backtest.check_no_leakage(
        _points_so_far, _GAMEWEEKS, upcoming, gameweeks=[(_TRAIN, 1), (_TRAIN, 3), (_VALIDATE, 1)]
    )


def _season_average(history: pl.DataFrame, upcoming: pl.DataFrame) -> pl.DataFrame:
    """Uses the whole season, so every gameweek sees the ones after it."""
    averages = history.group_by("season", "code").agg(pl.col("total_points").mean().alias("average"))
    return upcoming.join(averages, on=["season", "code"], how="left")


def _average_of_every_season(history: pl.DataFrame, upcoming: pl.DataFrame) -> pl.DataFrame:
    """Uses later seasons, as scaling by a whole-table mean would."""
    return upcoming.with_columns(pl.lit(history.get_column("total_points").mean(), pl.Float64).alias("average"))


@pytest.mark.parametrize("build_features", [_season_average, _average_of_every_season])
def test_features_using_later_gameweeks_leak(
    build_features: Callable[[pl.DataFrame, pl.DataFrame], pl.DataFrame],
) -> None:
    upcoming = backtest.summarise_upcoming_fixtures(_SCHEDULE, _GAMEWEEKS)

    with pytest.raises(ValueError, match="features leak: 2022-23 GW3"):
        backtest.check_no_leakage(build_features, _GAMEWEEKS, upcoming, gameweeks=[(_TRAIN, 3)])


class _Altered(_CountFixtures):
    """Fixture counts, altered before they're returned."""

    def __init__(self, alter: Callable[[pl.DataFrame], pl.DataFrame]) -> None:
        super().__init__()
        self._alter = alter

    def predict(self, rows: pl.DataFrame) -> pl.DataFrame:
        return self._alter(super().predict(rows))


@pytest.mark.parametrize(
    ("alter", "message"),
    [
        (lambda p: p.rename({"prediction": "points"}), "the model returned columns"),
        (lambda p: p.filter(pl.col("code") != 2), r"no prediction for 18 rows, such as \('2022-23', 1, 2, 1\)"),
        (
            lambda p: pl.concat([p, p.head(1).with_columns(horizon=pl.lit(2, pl.Int64))]),
            r"unexpected predictions for 1 rows, such as \('2022-23', \d, \d, 2\)",
        ),
        (lambda p: pl.concat([p, p.head(1)]), "more than one prediction for 1 rows"),
    ],
)
def test_a_model_without_exactly_one_prediction_for_each_row_raises(
    alter: Callable[[pl.DataFrame], pl.DataFrame], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _run(_Altered(alter))


@pytest.mark.parametrize("name", sorted(backtest.PREDICTORS))
def test_no_predictors_features_leak(name: str) -> None:
    upcoming = backtest.summarise_upcoming_fixtures(_SCHEDULE, _GAMEWEEKS)
    every_gameweek = sorted(_GAMEWEEKS.select("season", "gameweek").unique().rows())

    backtest.check_no_leakage(backtest.PREDICTORS[name].build_features, _GAMEWEEKS, upcoming, gameweeks=every_gameweek)
