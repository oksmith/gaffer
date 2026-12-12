import polars as pl
import polars.selectors as cs
import pytest

from gaffer.evaluation import backtest
from gaffer.history.gameweeks import TARGET_HORIZONS
from support.schedules import schedule_from_counts

_EARLIER = "2023-24"
_LATER = "2024-25"


def _gameweeks(rows: list[tuple[str, int, int, int, int]]) -> pl.DataFrame:
    """Per-gameweek rows from (season, gameweek, code, fixture_count, total_points), with made-up targets."""
    schema = {"season": pl.String, "gameweek": pl.Int64, "code": pl.Int64, "fixture_count": pl.Int64}
    table = pl.DataFrame(rows, schema=schema | {"total_points": pl.Int64}, orient="row")
    targets = {f"points_next_{horizon}": pl.col("gameweek") * 100 + horizon for horizon in TARGET_HORIZONS}
    return table.with_columns(minutes=pl.col("fixture_count") * 90, **targets)


# Player 1 has a double in GW3, player 2 a blank in GW2, player 3 joins in GW3.
_TWO_SEASONS = _gameweeks(
    [
        (_EARLIER, 1, 1, 1, 6),
        (_EARLIER, 2, 1, 1, 2),
        (_EARLIER, 3, 1, 2, 9),
        (_EARLIER, 4, 1, 1, 3),
        (_EARLIER, 1, 2, 1, 1),
        (_EARLIER, 2, 2, 0, 0),
        (_EARLIER, 3, 2, 1, 8),
        (_EARLIER, 4, 2, 1, 2),
        (_EARLIER, 3, 3, 1, 5),
        (_EARLIER, 4, 3, 1, 7),
        (_LATER, 1, 1, 1, 4),
        (_LATER, 2, 1, 1, 1),
        (_LATER, 1, 2, 1, 2),
        (_LATER, 2, 2, 1, 3),
    ]
)


_TWO_SEASONS_SCHEDULE = schedule_from_counts(_TWO_SEASONS)


def _predict_fixture_counts(_history: pl.DataFrame, upcoming: pl.DataFrame) -> pl.DataFrame:
    """Predicts each horizon's fixture count."""
    return upcoming.unpivot(index="code", on=cs.starts_with("fixtures_next_"), value_name="prediction").select(
        "code", pl.col("variable").str.extract(r"(\d+)$").cast(pl.Int64).alias("horizon"), "prediction"
    )


def _predict_from_everything(history: pl.DataFrame, upcoming: pl.DataFrame) -> pl.DataFrame:
    """Predicts the sum of every number it's given, so any change to its input changes its output."""
    history_total = history.select(cs.numeric().cast(pl.Float64).sum()).sum_horizontal().sum()
    predictions = _predict_fixture_counts(history, upcoming)
    return predictions.with_columns(pl.col("prediction").cast(pl.Float64).fill_null(0) + history_total)


def _recording(seen: list[tuple[pl.DataFrame, pl.DataFrame]]) -> backtest.Predictor:
    def predictor(history: pl.DataFrame, upcoming: pl.DataFrame) -> pl.DataFrame:
        seen.append((history, upcoming))
        return _predict_fixture_counts(history, upcoming)

    return predictor


def _run(predictor: backtest.Predictor, *, include_earlier_seasons: bool = False) -> pl.DataFrame:
    return backtest.run_backtest(
        _TWO_SEASONS,
        predictor,
        schedule=_TWO_SEASONS_SCHEDULE,
        name="test",
        include_earlier_seasons=include_earlier_seasons,
    )


def test_every_player_at_every_gameweek_gets_each_horizon() -> None:
    predictions = _run(_predict_fixture_counts)

    assert predictions.columns == backtest.PREDICTIONS_SCHEMA
    assert predictions.height == _TWO_SEASONS.height * len(TARGET_HORIZONS)
    assert predictions.get_column("predictor").unique().to_list() == ["test"]


def test_gameweeks_are_walked_in_order() -> None:
    seen: list[tuple[pl.DataFrame, pl.DataFrame]] = []
    _run(_recording(seen))

    steps = [upcoming.select("season", "gameweek").row(0) for _, upcoming in seen]
    assert steps == [(_EARLIER, 1), (_EARLIER, 2), (_EARLIER, 3), (_EARLIER, 4), (_LATER, 1), (_LATER, 2)]


def test_history_holds_only_this_seasons_earlier_gameweeks() -> None:
    seen: list[tuple[pl.DataFrame, pl.DataFrame]] = []
    _run(_recording(seen))

    for history, upcoming in seen:
        season, gameweek = upcoming.select("season", "gameweek").row(0)
        assert history.get_column("season").unique().to_list() in ([], [season])
        assert history.filter(pl.col("gameweek") >= gameweek).is_empty()


def test_history_can_include_earlier_seasons_but_never_later_ones() -> None:
    seen: list[tuple[pl.DataFrame, pl.DataFrame]] = []
    _run(_recording(seen), include_earlier_seasons=True)

    history, _ = seen[4]  # the later season's GW1
    assert history.select("season", "gameweek").unique().sort("gameweek").rows() == [
        (_EARLIER, 1),
        (_EARLIER, 2),
        (_EARLIER, 3),
        (_EARLIER, 4),
    ]
    first_history, _ = seen[0]
    assert first_history.is_empty()


def test_history_is_empty_at_a_seasons_first_gameweek() -> None:
    seen: list[tuple[pl.DataFrame, pl.DataFrame]] = []
    _run(_recording(seen))

    history, _ = seen[4]  # the later season's GW1
    assert history.is_empty()
    assert history.columns == _TWO_SEASONS.columns


def test_upcoming_holds_fixture_counts_and_nothing_else() -> None:
    seen: list[tuple[pl.DataFrame, pl.DataFrame]] = []
    _run(_recording(seen))

    _, upcoming = seen[0]
    assert upcoming.columns == backtest.UPCOMING_SCHEMA


def test_upcoming_counts_doubles_blanks_and_runs_out_at_the_seasons_end() -> None:
    seen: list[tuple[pl.DataFrame, pl.DataFrame]] = []
    _run(_recording(seen))

    _, gameweek_one = seen[0]
    assert gameweek_one.sort("code").select("code", "fixtures_next_1", "fixtures_next_3", "fixtures_next_5").rows() == [
        (1, 1, 4, None),
        (2, 1, 2, None),
    ]


def test_upcoming_counts_come_from_the_schedule() -> None:
    # The schedule gives player 1 a double in the later season's GW2, which the per-gameweek rows don't have.
    schedule = pl.concat(
        [_TWO_SEASONS_SCHEDULE, pl.DataFrame([(_LATER, 2, 1)], schema=_TWO_SEASONS_SCHEDULE.schema, orient="row")]
    )
    seen: list[tuple[pl.DataFrame, pl.DataFrame]] = []

    backtest.run_backtest(_TWO_SEASONS, _recording(seen), schedule=schedule, name="test")

    _, later_gameweek_two = seen[5]
    assert later_gameweek_two.sort("code").select("code", "fixtures_next_1").rows() == [(1, 2), (2, 1)]


def test_the_actual_is_the_matching_target() -> None:
    predictions = _run(_predict_fixture_counts)

    row = predictions.filter(pl.col("season") == _EARLIER, pl.col("gameweek") == 2, pl.col("code") == 1)
    assert row.sort("horizon").select("horizon", "actual").rows() == [(1, 201), (3, 203), (5, 205)]


def test_the_actual_is_null_past_the_seasons_end() -> None:
    gameweeks = _TWO_SEASONS.with_columns(pl.lit(None, pl.Int64).alias("points_next_5"))

    predictions = backtest.run_backtest(gameweeks, _predict_fixture_counts, schedule=_TWO_SEASONS_SCHEDULE, name="test")

    assert predictions.filter(pl.col("horizon") == 5).get_column("actual").null_count() == _TWO_SEASONS.height


def test_no_gameweeks_gives_an_empty_table_with_the_schema() -> None:
    predictions = backtest.run_backtest(
        _TWO_SEASONS.clear(), _predict_fixture_counts, schedule=_TWO_SEASONS_SCHEDULE.clear(), name="test"
    )

    assert predictions.is_empty()
    assert predictions.columns == backtest.PREDICTIONS_SCHEMA


def test_a_predictor_returning_the_wrong_columns_raises() -> None:
    def wrong_columns(history: pl.DataFrame, upcoming: pl.DataFrame) -> pl.DataFrame:
        return _predict_fixture_counts(history, upcoming).rename({"prediction": "points"})

    with pytest.raises(
        ValueError, match=rf"{_EARLIER} GW1: the predictor returned columns \['code', 'horizon', 'points'\]"
    ):
        _run(wrong_columns)


def test_a_predictor_missing_a_player_raises() -> None:
    def drops_player_two(history: pl.DataFrame, upcoming: pl.DataFrame) -> pl.DataFrame:
        return _predict_fixture_counts(history, upcoming).filter(pl.col("code") != 2)

    with pytest.raises(
        ValueError, match=rf"{_EARLIER} GW1: no prediction for \(code, horizon\) \[\(2, 1\), \(2, 3\), \(2, 5\)\]"
    ):
        _run(drops_player_two)


def test_a_predictor_predicting_for_an_unknown_player_or_horizon_raises() -> None:
    def adds_a_horizon(history: pl.DataFrame, upcoming: pl.DataFrame) -> pl.DataFrame:
        predictions = _predict_fixture_counts(history, upcoming)
        return pl.concat(
            [predictions, predictions.filter(pl.col("horizon") == 1).with_columns(horizon=pl.lit(2, pl.Int64))]
        )

    with pytest.raises(
        ValueError, match=rf"{_EARLIER} GW1: unexpected predictions for \(code, horizon\) \[\(1, 2\), \(2, 2\)\]"
    ):
        _run(adds_a_horizon)


def test_a_predictor_predicting_twice_for_one_player_and_horizon_raises() -> None:
    def predicts_twice(history: pl.DataFrame, upcoming: pl.DataFrame) -> pl.DataFrame:
        predictions = _predict_fixture_counts(history, upcoming)
        return pl.concat([predictions, predictions.head(1)])

    with pytest.raises(
        ValueError, match=rf"{_EARLIER} GW1: more than one prediction for \(code, horizon\) \[\(1, 1\)\]"
    ):
        _run(predicts_twice)


def _change_from(gameweeks: pl.DataFrame, *, season: str, gameweek: int) -> pl.DataFrame:
    """Every number from (season, gameweek) onwards changed, except the keys and the fixture counts."""
    from_then_on = (pl.col("season") > season) | ((pl.col("season") == season) & (pl.col("gameweek") >= gameweek))
    stats = cs.numeric() - cs.by_name("gameweek", "code", "fixture_count")
    return gameweeks.with_columns(pl.when(from_then_on).then(stats + 1000).otherwise(stats).name.keep())


@pytest.mark.parametrize("include_earlier_seasons", [False, True])
@pytest.mark.parametrize(("season", "gameweek"), [(_EARLIER, 1), (_EARLIER, 3), (_LATER, 1), (_LATER, 2)])
def test_nothing_from_a_gameweek_onwards_reaches_its_predictions(
    season: str, gameweek: int, include_earlier_seasons: bool
) -> None:
    changed = _change_from(_TWO_SEASONS, season=season, gameweek=gameweek)
    at_gameweek = (pl.col("season") == season) & (pl.col("gameweek") == gameweek)
    assert not changed.filter(at_gameweek).equals(_TWO_SEASONS.filter(at_gameweek))

    def predictions(gameweeks: pl.DataFrame) -> pl.DataFrame:
        table = backtest.run_backtest(
            gameweeks,
            _predict_from_everything,
            schedule=_TWO_SEASONS_SCHEDULE,
            name="test",
            include_earlier_seasons=include_earlier_seasons,
        )
        return table.filter(at_gameweek).select("code", "horizon", "prediction").sort("code", "horizon")

    assert predictions(changed).equals(predictions(_TWO_SEASONS))
