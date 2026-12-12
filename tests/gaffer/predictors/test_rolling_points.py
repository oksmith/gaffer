import polars as pl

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
    """One player to predict at GW10, with their fixture counts for each horizon."""
    counts = {f"fixtures_next_{horizon}": [count] for horizon, count in zip(TARGET_HORIZONS, fixtures, strict=True)}
    return pl.DataFrame(
        {"season": [_SEASON], "gameweek": [10], "code": [code], **counts},
        schema={name: pl.String if name == "season" else pl.Int64 for name in backtest.UPCOMING_SCHEMA},
    )


def _predictions(history: pl.DataFrame, upcoming: pl.DataFrame) -> list[tuple[int, float | None]]:
    """(horizon, prediction) pairs for the one player."""
    return rolling_points.predict(history, upcoming).sort("horizon").select("horizon", "prediction").rows()


def test_the_rate_is_points_per_fixture_over_the_last_five_gameweeks() -> None:
    history = _history([(1, 1, 100), (2, 1, 100), (3, 1, 2), (4, 1, 4), (5, 1, 6), (6, 1, 8), (7, 1, 10)])

    assert _predictions(history, _upcoming()) == [(1, 6.0), (3, 18.0), (5, 30.0)]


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


def test_earlier_seasons_count_when_the_runner_hands_them_over() -> None:
    history = pl.concat([_history([(37, 1, 10), (38, 1, 10)], season="2023-24"), _history([(1, 1, 4)])])

    assert _predictions(history, _upcoming())[0] == (1, 8.0)


def test_the_baseline_runs_through_the_backtest() -> None:
    gameweeks = _history([(1, 1, 2), (2, 1, 4), (3, 2, 9)]).with_columns(
        **{f"points_next_{horizon}": pl.lit(None, pl.Int64) for horizon in TARGET_HORIZONS}
    )

    predictions = backtest.run_backtest(
        gameweeks, rolling_points.predict, schedule=schedule_from_counts(gameweeks), name="rolling-points"
    )

    at_gameweek_three = predictions.filter(pl.col("gameweek") == 3, pl.col("horizon") == 1)
    assert at_gameweek_three.get_column("prediction").to_list() == [6.0]
