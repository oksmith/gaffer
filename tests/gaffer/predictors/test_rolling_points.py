import polars as pl
import pytest

from gaffer.evaluation import backtest
from gaffer.history.gameweeks import TARGET_HORIZONS
from gaffer.predictors import rolling_points
from support.schedules import schedule_from_counts

_SEASON = "2024-25"


def _history(rows: list[tuple[int, int, int]], *, season: str = _SEASON, code: int = 1) -> pl.DataFrame:
    """One player's per-gameweek rows from (gameweek, fixture_count, total_points)."""
    return pl.DataFrame(
        [(season, gameweek, code, fixtures, points) for gameweek, fixtures, points in rows],
        schema={
            "season": pl.String,
            "gameweek": pl.Int64,
            "code": pl.Int64,
            "fixture_count": pl.Int64,
            "total_points": pl.Int64,
        },
        orient="row",
    )


def _upcoming(fixtures: tuple[int | None, int | None, int | None] = (1, 3, 5), *, code: int = 1) -> pl.DataFrame:
    """One player to predict at GW10, with their fixture counts for each horizon, every fixture rated 3."""
    counts = {f"fixtures_next_{horizon}": [count] for horizon, count in zip(TARGET_HORIZONS, fixtures, strict=True)}
    difficulties = {f"difficulty_next_{horizon}": [3.0] for horizon in TARGET_HORIZONS}
    return pl.DataFrame({"season": [_SEASON], "gameweek": [10], "code": [code], **counts, **difficulties}).select(
        backtest.UPCOMING_SCHEMA
    )


def _predictions(
    history: pl.DataFrame, upcoming: pl.DataFrame, *, window_gameweeks: int = 5
) -> list[tuple[int, float | None]]:
    """(horizon, prediction) pairs for the one player."""
    rows = rolling_points.build_features(window_gameweeks)(history, upcoming)
    return rolling_points.RollingPoints().predict(rows).sort("horizon").select("horizon", "prediction").rows()


@pytest.mark.parametrize(("window_gameweeks", "rate"), [(5, 6.0), (3, 8.0), (1, 10.0)])
def test_the_rate_is_points_per_fixture_over_the_window(window_gameweeks: int, rate: float) -> None:
    history = _history([(1, 1, 100), (2, 1, 100), (3, 1, 2), (4, 1, 4), (5, 1, 6), (6, 1, 8), (7, 1, 10)])

    predictions = _predictions(history, _upcoming(), window_gameweeks=window_gameweeks)

    assert predictions == [(1, rate), (3, 3 * rate), (5, 5 * rate)]


def test_a_double_in_the_window_counts_as_two_fixtures() -> None:
    history = _history([(1, 2, 10), (2, 1, 2)])

    assert _predictions(history, _upcoming())[0] == (1, 4.0)


def test_gameweeks_without_a_fixture_are_skipped_in_the_window() -> None:
    history = _history([(1, 1, 1), (2, 1, 2), (3, 0, 0), (4, 1, 4), (5, 1, 5), (6, 1, 6), (7, 0, 0)])

    assert _predictions(history, _upcoming())[0] == (1, 3.6)


def test_fixtures_without_minutes_count_at_zero_points() -> None:
    history = _history([(1, 1, 9), (2, 1, 0), (3, 1, 0)])

    assert _predictions(history, _upcoming())[0] == (1, 3.0)


def test_the_prediction_scales_with_the_fixtures_in_the_horizon() -> None:
    history = _history([(1, 1, 5)])

    assert _predictions(history, _upcoming((0, 4, 6))) == [(1, 0.0), (3, 20.0), (5, 30.0)]


def test_a_player_with_fewer_than_five_gameweeks_uses_what_there_is() -> None:
    history = _history([(1, 1, 3), (2, 1, 7)])

    assert _predictions(history, _upcoming())[0] == (1, 5.0)


def test_a_player_with_no_history_gets_no_prediction() -> None:
    history = _history([(1, 1, 3)], code=2)

    assert _predictions(history, _upcoming()) == [(1, None), (3, None), (5, None)]


def test_a_player_with_only_blanks_so_far_gets_no_prediction() -> None:
    history = _history([(1, 0, 0), (2, 0, 0)])

    assert _predictions(history, _upcoming()) == [(1, None), (3, None), (5, None)]


def test_a_horizon_past_the_seasons_end_gets_no_prediction() -> None:
    history = _history([(1, 1, 4)])

    assert _predictions(history, _upcoming((1, None, None))) == [(1, 4.0), (3, None), (5, None)]


def test_earlier_seasons_are_left_out_of_the_window() -> None:
    history = pl.concat([_history([(37, 1, 10), (38, 1, 10)], season="2023-24"), _history([(1, 1, 4)])])

    assert _predictions(history, _upcoming())[0] == (1, 4.0)


def test_the_gameweek_predicted_and_later_ones_are_left_out_of_the_window() -> None:
    history = _history([(9, 1, 4), (10, 1, 100), (11, 1, 100)])

    assert _predictions(history, _upcoming())[0] == (1, 4.0)


def test_the_baseline_runs_through_the_backtest() -> None:
    gameweeks = _history([(1, 1, 2), (2, 1, 4), (3, 2, 9)]).with_columns(
        **{f"points_next_{horizon}": pl.lit(None, pl.Int64) for horizon in TARGET_HORIZONS}
    )

    predictions = backtest.run_backtest(
        gameweeks,
        backtest.PREDICTORS["rolling-points"],
        schedule=schedule_from_counts(gameweeks),
        name="rolling-points",
    )

    at_gameweek_three = predictions.filter(pl.col("gameweek") == 3, pl.col("horizon") == 1)
    assert at_gameweek_three.get_column("prediction").to_list() == [6.0]
