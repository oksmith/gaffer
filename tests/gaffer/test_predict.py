from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest

from gaffer import predict
from gaffer.evaluation import backtest
from gaffer.history.live import LiveGameweek
from support.live_files import arsenal_v_burnley, fixture, write_snapshot

_LIVE = "2026-27"


def _gameweek(gameweek: int, deadline: str) -> LiveGameweek:
    return LiveGameweek(id=gameweek, deadline_time=datetime.fromisoformat(deadline), data_checked=False)


_GAMEWEEKS = [
    _gameweek(2, "2026-09-01T17:30:00Z"),
    _gameweek(1, "2026-08-21T17:30:00Z"),
    _gameweek(3, "2026-09-08T17:30:00Z"),
]


def test_the_gameweek_to_predict_is_the_first_with_a_deadline_after_the_fetch() -> None:
    fetched_at = datetime(2026, 8, 25, tzinfo=UTC)

    assert predict.first_gameweek_after(_GAMEWEEKS, fetched_at) == 2


def test_a_deadline_at_the_fetch_time_has_passed() -> None:
    fetched_at = datetime(2026, 9, 1, 17, 30, tzinfo=UTC)

    assert predict.first_gameweek_after(_GAMEWEEKS, fetched_at) == 3


def test_no_deadline_after_the_fetch_gives_none() -> None:
    assert predict.first_gameweek_after(_GAMEWEEKS, datetime(2026, 9, 9, tzinfo=UTC)) is None


def _schedule(*rows: tuple[int, int]) -> pl.DataFrame:
    """A live schedule with only the columns the counts read, from (gameweek, code) per fixture."""
    return pl.DataFrame(
        [(_LIVE, gameweek, code) for gameweek, code in rows], schema=["season", "gameweek", "code"], orient="row"
    )


def _predict_fixture_counts(_history: pl.DataFrame, upcoming: pl.DataFrame) -> pl.DataFrame:
    return upcoming.unpivot(index="code", on=["fixtures_next_1", "fixtures_next_3", "fixtures_next_5"]).select(
        "code",
        pl.col("variable").str.extract(r"(\d+)$").cast(pl.Int64).alias("horizon"),
        pl.col("value").alias("prediction"),
    )


def test_every_player_in_the_schedule_gets_each_horizon_at_the_gameweek() -> None:
    schedule = _schedule(*((gameweek, code) for gameweek in range(4, 10) for code in (1, 2)))

    predictions = predict.predict_upcoming(pl.DataFrame(), schedule, _predict_fixture_counts, gameweek=4, name="counts")

    assert predictions.columns == backtest.PREDICTIONS_SCHEMA
    assert predictions.sort("code", "horizon").select("season", "gameweek", "code", "horizon", "prediction").rows() == [
        (_LIVE, 4, 1, 1, 1.0),
        (_LIVE, 4, 1, 3, 3.0),
        (_LIVE, 4, 1, 5, 5.0),
        (_LIVE, 4, 2, 1, 1.0),
        (_LIVE, 4, 2, 3, 3.0),
        (_LIVE, 4, 2, 5, 5.0),
    ]
    assert predictions.get_column("actual").null_count() == predictions.height
    assert predictions.get_column("predictor").unique().to_list() == ["counts"]


def test_a_player_without_fixtures_in_the_window_is_still_predicted() -> None:
    # Player 2's only fixture is in GW14, which is under way: none from GW15 on.
    schedule = _schedule(*((gameweek, 1) for gameweek in range(14, 21)), (14, 2))

    predictions = predict.predict_upcoming(
        pl.DataFrame(), schedule, _predict_fixture_counts, gameweek=15, name="counts"
    )

    assert predictions.filter(pl.col("code") == 2).sort("horizon").get_column("prediction").to_list() == [0, 0, 0]


def test_the_predictor_is_given_the_history() -> None:
    history = pl.DataFrame({"season": [_LIVE], "gameweek": [3], "code": [1]})
    seen: list[pl.DataFrame] = []

    def recording(history: pl.DataFrame, upcoming: pl.DataFrame) -> pl.DataFrame:
        seen.append(history)
        return _predict_fixture_counts(history, upcoming)

    predict.predict_upcoming(history, _schedule((4, 1)), recording, gameweek=4, name="counts")

    assert seen[0].equals(history)


def test_a_predictor_missing_a_player_raises() -> None:
    def missing_player_two(history: pl.DataFrame, upcoming: pl.DataFrame) -> pl.DataFrame:
        return _predict_fixture_counts(history, upcoming).filter(pl.col("code") != 2)

    with pytest.raises(ValueError, match=r"2026-27 GW4: no prediction for \(code, horizon\) \[\(2, 1\)"):
        predict.predict_upcoming(
            pl.DataFrame(), _schedule((4, 1), (4, 2)), missing_player_two, gameweek=4, name="counts"
        )


def _snapshot(raw_dir: Path, *, fetched_at: str) -> None:
    """GW1 to 3 checked (Arsenal's player 10 scoring 2, 4 and 6), GW4 and 5 to come, GW4's deadline 2026-09-11."""
    history = [
        row
        for gameweek, points in ((1, 2), (2, 4), (3, 6))
        for row in arsenal_v_burnley(gameweek, gameweek, total_points=points)
    ]
    write_snapshot(
        raw_dir,
        history,
        gameweeks=(1, 2, 3, 4, 5),
        checked_gameweeks=(1, 2, 3),
        fixtures=[fixture(4, 4, home=1, away=2), fixture(5, 5, home=2, away=1)],
        fetched_at=fetched_at,
    )


def _run(tmp_path: Path) -> Path:
    return predict.run_predict(
        "rolling-points",
        history_dir=tmp_path / "history",
        raw_dir=tmp_path / "raw",
        predictions_dir=tmp_path / "predictions",
        seasons=(_LIVE,),
    )


def test_run_predict_saves_the_next_gameweeks_predictions_under_the_fetch_time(tmp_path: Path) -> None:
    _snapshot(tmp_path / "raw", fetched_at="2026-09-10T08:00:00Z")

    path = _run(tmp_path)

    assert path == tmp_path / "predictions" / "upcoming" / "rolling-points" / "2026-09-10T080000Z.parquet"
    saved = pl.read_parquet(path)
    player_ten = saved.filter(pl.col("code") == 1010).sort("horizon")
    # Points per fixture over GW1 to 3 is 4; GW4 has 1 fixture, and GW4 to 6 runs past GW5, the last scheduled.
    assert player_ten.select("season", "gameweek", "horizon", "prediction").rows() == [
        (_LIVE, 4, 1, 4.0),
        (_LIVE, 4, 3, None),
        (_LIVE, 4, 5, None),
    ]


def test_run_predict_never_overwrites_a_run(tmp_path: Path) -> None:
    _snapshot(tmp_path / "raw", fetched_at="2026-09-10T08:00:00Z")
    path = _run(tmp_path)
    saved = path.read_bytes()

    with pytest.raises(FileExistsError, match="2026-09-10T080000Z.parquet already exists"):
        _run(tmp_path)

    assert path.read_bytes() == saved


def test_run_predict_with_no_gameweek_left_raises(tmp_path: Path) -> None:
    _snapshot(tmp_path / "raw", fetched_at="2026-09-20T08:00:00Z")

    with pytest.raises(ValueError, match="no gameweek left to predict in 2026-27"):
        _run(tmp_path)
