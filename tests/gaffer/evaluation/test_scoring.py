import math

import polars as pl
import pytest

from gaffer.evaluation import scoring

_SEASON = "2023-24"


def _predictions(*rows: tuple, predictor: str = "p", season: str = _SEASON, horizon: int = 1) -> pl.DataFrame:
    """Predictions from (gameweek, code, prediction, actual) rows."""
    return pl.DataFrame(
        [
            (season, gameweek, code, horizon, prediction, actual, predictor)
            for gameweek, code, prediction, actual in rows
        ],
        schema={
            "season": pl.String,
            "gameweek": pl.Int64,
            "code": pl.Int64,
            "horizon": pl.Int64,
            "prediction": pl.Float64,
            "actual": pl.Int64,
            "predictor": pl.String,
        },
        orient="row",
    )


def _gameweeks(*rows: tuple, season: str = _SEASON) -> pl.DataFrame:
    """Per-gameweek rows from (gameweek, code, position, minutes)."""
    return pl.DataFrame(
        [(season, *row) for row in rows],
        schema={
            "season": pl.String,
            "gameweek": pl.Int64,
            "code": pl.Int64,
            "position": pl.String,
            "minutes": pl.Int64,
        },
        orient="row",
    )


def _every_gameweek(
    codes: tuple[int, ...], gameweeks: range, *, minutes: int = 90, season: str = _SEASON
) -> pl.DataFrame:
    return _gameweeks(*((gameweek, code, "MID", minutes) for gameweek in gameweeks for code in codes), season=season)


def _row(scores: pl.DataFrame, players: str = "all") -> dict:
    return scores.filter(pl.col("players") == players).drop("players").row(0, named=True)


def test_scores_are_the_errors_of_prediction_minus_actual() -> None:
    predictions = _predictions((2, 1, 3.0, 1), (2, 2, 0.0, 4))

    row = _row(scoring.score(predictions, _every_gameweek((1, 2), range(1, 3)), by=["predictor"]))

    assert row["predictor"] == "p"
    assert row["rows"] == 2
    assert row["mae"] == 3.0
    assert row["rmse"] == pytest.approx(math.sqrt((4 + 16) / 2))
    assert row["mean_error"] == -1.0


def test_rank_correlation_is_within_each_gameweek_then_averaged() -> None:
    # Perfectly ordered in GW2, reversed in GW3: on their own, the values would look well ordered.
    predictions = _predictions((2, 1, 1.0, 1), (2, 2, 2.0, 2), (3, 1, 10.0, 20), (3, 2, 20.0, 10))

    row = _row(scoring.score(predictions, _every_gameweek((1, 2), range(1, 4)), by=["predictor"]))

    assert row["spearman"] == pytest.approx(0.0)


def test_a_gameweek_whose_ranks_cannot_be_compared_is_left_out_of_the_average() -> None:
    predictions = _predictions((2, 1, 1.0, 1), (2, 2, 2.0, 2), (3, 1, 5.0, 3), (3, 2, 5.0, 4))

    row = _row(scoring.score(predictions, _every_gameweek((1, 2), range(1, 4)), by=["predictor"]))

    assert row["spearman"] == pytest.approx(1.0)


def test_recent_players_had_minutes_in_the_five_gameweeks_before() -> None:
    # At GW7: player 1 played GW2, player 2 only GW1 (six gameweeks back), player 3 only GW7 itself.
    gameweeks = _gameweeks(
        *((gameweek, 1, "MID", 90 if gameweek == 2 else 0) for gameweek in range(1, 8)),
        *((gameweek, 2, "MID", 90 if gameweek == 1 else 0) for gameweek in range(1, 8)),
        *((gameweek, 3, "MID", 90 if gameweek == 7 else 0) for gameweek in range(1, 8)),
    )
    predictions = _predictions((7, 1, 1.0, 1), (7, 2, 1.0, 1), (7, 3, 1.0, 1))

    scores = scoring.score(predictions, gameweeks, by=["predictor"])

    assert scores.select("players", "rows").sort("players").rows() == [("all", 3), ("recent", 1)]


def test_minutes_last_season_dont_make_a_player_recent() -> None:
    gameweeks = pl.concat([_every_gameweek((1,), range(34, 39), season="2022-23"), _every_gameweek((1,), range(1, 2))])

    scores = scoring.score(_predictions((1, 1, 1.0, 1)), gameweeks, by=["predictor"])

    assert scores.get_column("players").to_list() == ["all"]


def test_scores_split_by_season_split_and_position() -> None:
    gameweeks = pl.concat(
        [
            _every_gameweek((1,), range(1, 3), season="2022-23"),
            _gameweeks((1, 1, "MID", 90), (2, 1, "MID", 90), (1, 2, "DEF", 90), (2, 2, "DEF", 90)),
        ]
    )
    predictions = pl.concat(
        [_predictions((2, 1, 1.0, 1), season="2022-23"), _predictions((2, 1, 1.0, 1), (2, 2, 1.0, 1))]
    )

    scores = scoring.score(predictions, gameweeks, by=["split", "position"])

    assert scores.filter(pl.col("players") == "all").sort("split", "position").select(
        "split", "position", "rows"
    ).rows() == [
        ("train", "MID", 1),
        ("validate", "DEF", 1),
        ("validate", "MID", 1),
    ]


def test_rows_past_the_seasons_end_are_not_scored() -> None:
    predictions = _predictions((2, 1, 1.0, 1), (2, 2, None, None))

    row = _row(scoring.score(predictions, _every_gameweek((1, 2), range(1, 3)), by=["predictor"]))

    assert row["rows"] == 1


def test_a_missing_prediction_raises() -> None:
    with pytest.raises(ValueError, match=r"1 rows have no prediction; compare predictors with comparable\(\)"):
        scoring.score(_predictions((2, 1, None, 1)), _every_gameweek((1,), range(1, 3)), by=["predictor"])


def test_the_holdout_raises() -> None:
    predictions = _predictions((2, 1, 1.0, 1), season="2025-26")

    with pytest.raises(ValueError, match="sealed holdout"):
        scoring.score(predictions, _every_gameweek((1,), range(1, 3), season="2025-26"), by=["predictor"])


def test_a_prediction_without_a_per_gameweek_row_raises() -> None:
    with pytest.raises(ValueError, match=r"no per-gameweek row for 1 predictions, such as \('2023-24', 2, 9\)"):
        scoring.score(_predictions((2, 9, 1.0, 1)), _every_gameweek((1,), range(1, 3)), by=["predictor"])


def test_comparable_keeps_only_rows_every_predictor_predicted() -> None:
    predictions = pl.concat(
        [
            _predictions((1, 1, None, 1), (2, 1, 2.0, 1), (2, 2, 2.0, 1), predictor="baseline"),
            _predictions((1, 1, 3.0, 1), (2, 1, 3.0, 1), (2, 2, 3.0, 1), predictor="model"),
        ]
    )

    kept = scoring.comparable(predictions)

    assert kept.sort("predictor", "code").select("predictor", "gameweek", "code").rows() == [
        ("baseline", 2, 1),
        ("baseline", 2, 2),
        ("model", 2, 1),
        ("model", 2, 2),
    ]


def test_comparable_keeps_rows_only_one_predictor_has_out() -> None:
    predictions = pl.concat(
        [
            _predictions((2, 1, 2.0, 1), predictor="baseline"),
            _predictions((2, 1, 3.0, 1), (2, 2, 3.0, 1), predictor="model"),
        ]
    )

    assert scoring.comparable(predictions).get_column("code").to_list() == [1, 1]


def test_scores_split_by_season_and_gameweek_rank_within_each() -> None:
    gameweeks = pl.concat(
        [_every_gameweek((1, 2), range(1, 3), season="2022-23"), _every_gameweek((1, 2), range(1, 3))]
    )
    predictions = pl.concat(
        [_predictions((2, 1, 1.0, 1), (2, 2, 2.0, 2), season="2022-23"), _predictions((2, 1, 1.0, 2), (2, 2, 2.0, 1))]
    )

    scores = scoring.score(predictions, gameweeks, by=["season", "gameweek"]).filter(pl.col("players") == "all")

    assert scores.sort("season").select("season", "gameweek", "spearman").rows() == [
        ("2022-23", 2, pytest.approx(1.0)),
        ("2023-24", 2, pytest.approx(-1.0)),
    ]
