"""Writes small Understat files for the history tests, shaped like Kaggle's, xGTables' and vaastav's copies."""

import csv
import io
from collections.abc import Sequence
from pathlib import Path

import polars as pl


def match_row(match_id: int, *, date: str, home: str, away: str, **stats: object) -> dict:
    """One row of a vaastav player file: the player's stats in one match. The season is the date's."""
    row: dict[str, object] = {
        "goals": 0,
        "shots": 0,
        "xG": 0.0,
        "time": 90,
        "position": "MC",
        "h_team": home,
        "a_team": away,
        "h_goals": 1,
        "a_goals": 0,
        "date": date,
        "id": match_id,
        "season": _start_year(date),
        "roster_id": 1000 + match_id,
        "xA": 0.0,
        "assists": 0,
        "key_passes": 0,
        "npg": 0,
        "npxG": 0.0,
        "xGChain": 0.0,
        "xGBuildup": 0.0,
    }
    return row | stats


def write_player_file(understat_dir: Path, folder: str, file_name: str, rows: Sequence[dict]) -> None:
    """A player's file, as `{Name}_{understat_id}.csv`, in one of vaastav's season folders."""
    _write_csv(understat_dir / folder / file_name, match_row(1, date="2024-08-17", home="A", away="B"), rows)


def kaggle_game(match_id: int, *, date: str, home: str, away: str, league: str = "EPL") -> dict:
    """One row of the Kaggle dataset's general_game_stats.csv. The season is the date's start year."""
    return {
        "id": match_id,
        "date": f"{date} 15:00:00",
        "season": _start_year(date),
        "h_goals": 1,
        "a_goals": 0,
        "team_h": home,
        "team_a": away,
        "league": league,
    }


def kaggle_lineup(match_id: int, player_id: int, player: str, **stats: object) -> dict:
    """One row of the Kaggle dataset's lineup_stats.csv: a player's stats in one match."""
    row: dict[str, object] = {
        "match_id": match_id,
        "goals": 0,
        "own_goals": 0,
        "shots": 0,
        "xG": 0.0,
        "time": 90,
        "player_id": player_id,
        "team_id": 1,
        "position": "MC",
        "player": player,
        "h_a": "h",
        "key_passes": 0,
        "assists": 0,
        "xA": 0.0,
        "xGChain": 0.0,
        "xGBuildup": 0.0,
    }
    return row | stats


def kaggle_shot(match_id: int, player_id: int, *, xg: float, situation: str = "OpenPlay", result: str = "Goal") -> dict:
    """One row of the Kaggle dataset's game_events.csv: a shot."""
    return {"match_id": match_id, "player_id": player_id, "xG": xg, "situation": situation, "result": result}


def write_kaggle_files(
    kaggle_dir: Path, games: Sequence[dict], lineups: Sequence[dict], shots: Sequence[dict] = ()
) -> None:
    """The three files of the Kaggle dataset the Understat build reads. Empty lists write headers only."""
    _write_csv(kaggle_dir / "general_game_stats.csv", kaggle_game(1, date="2016-08-13", home="A", away="B"), games)
    _write_csv(kaggle_dir / "lineup_stats.csv", kaggle_lineup(1, 1, "A"), lineups)
    _write_csv(kaggle_dir / "game_events.csv", kaggle_shot(1, 1, xg=0.1), shots)


def xgtables_fixture(match_id: int, *, date: str, home: str, away: str, score: str = "1-0") -> dict:
    """One row of an xGTables season's fixtures.csv."""
    return {"understat_id": match_id, "date": date, "home": home, "away": away, "score": score}


def xgtables_appearance(match_id: int, player_id: int, player: str, **stats: object) -> dict:
    """One row of an xGTables season's appearances.csv: a player's stats in one match."""
    row: dict[str, object] = {
        "understat_id": match_id,
        "player_id": player_id,
        "side": "h",
        "player": player,
        "position": "MC",
        "minutes": 90,
        "goals": 0,
        "shots": 0,
        "key_passes": 0,
        "assists": 0,
        "xg": 0.0,
        "xa": 0.0,
        "xg_chain": 0.0,
        "xg_buildup": 0.0,
    }
    return row | stats


def xgtables_shot(
    match_id: int, player_id: int, *, xg: float, situation: str = "OpenPlay", result: str = "Goal"
) -> dict:
    """One row of an xGTables season's shots.csv."""
    return {
        "understat_id": match_id,
        "player_id": player_id,
        "understat_xg": xg,
        "situation": situation,
        "result": result,
    }


def write_xgtables_files(
    season_dir: Path, fixtures: Sequence[dict], appearances: Sequence[dict], shots: Sequence[dict] = ()
) -> None:
    """The three files of an xGTables season the Understat build reads. Empty lists write headers only."""
    _write_csv(season_dir / "fixtures.csv", xgtables_fixture(1, date="2024-08-17", home="A", away="B"), fixtures)
    _write_csv(season_dir / "appearances.csv", xgtables_appearance(1, 1, "A"), appearances)
    _write_csv(season_dir / "shots.csv", xgtables_shot(1, 1, xg=0.1), shots)


def write_understat_table(path: Path, rows: Sequence[tuple[str, int, int, float, float]] = ()) -> Path:
    """The table `build-understat` saves, with only the columns the per-gameweek table reads.

    `rows` are (season, fixture_id, code, xg, xa).
    """
    schema = {"season": pl.String, "fixture_id": pl.Int64, "code": pl.Int64, "xg": pl.Float64, "xa": pl.Float64}
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows, schema=schema, orient="row").write_parquet(path)
    return path


def _start_year(date: str) -> int:
    year, month = int(date[:4]), int(date[5:7])
    return year if month >= 7 else year - 1


def _write_csv(path: Path, example: dict, rows: Sequence[dict]) -> None:
    """Write `rows` under the columns of `example`."""
    out = io.StringIO()
    writer = csv.DictWriter(out, list(example))
    writer.writeheader()
    writer.writerows(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(out.getvalue(), encoding="utf-8")
