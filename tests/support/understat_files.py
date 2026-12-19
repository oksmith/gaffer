"""Writes small vaastav-shaped Understat player files (one per player, every league) for the history tests."""

import csv
import io
from pathlib import Path


def match_row(match_id: int, *, date: str, home: str, away: str, **stats: object) -> dict:
    """One row of an Understat player file: the player's stats in one match. The season is the date's."""
    year, month = int(date[:4]), int(date[5:7])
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
        "season": year if month >= 7 else year - 1,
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


def write_player_file(understat_dir: Path, folder: str, file_name: str, rows: list[dict]) -> None:
    """A player's file, as `{Name}_{understat_id}.csv`, in one of vaastav's season folders."""
    out = io.StringIO()
    writer = csv.DictWriter(out, list(match_row(1, date="2024-08-17", home="A", away="B")))
    writer.writeheader()
    writer.writerows(rows)
    path = understat_dir / folder / file_name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(out.getvalue(), encoding="utf-8")


def write_fpl_teams(history_dir: Path, season: str, names: list[str]) -> None:
    """An FPL season's teams.csv, which is all the Understat loader reads from FPL's history."""
    path = history_dir / season / "teams.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = "".join(f"{team_id},{name}\n" for team_id, name in enumerate(names, start=1))
    path.write_text(f"id,name\n{rows}", encoding="utf-8")


def kaggle_game(match_id: int, *, date: str, home: str, away: str, league: str = "EPL") -> dict:
    """One row of the Kaggle dataset's general_game_stats.csv. The season is the date's start year."""
    year, month = int(date[:4]), int(date[5:7])
    return {
        "id": match_id,
        "date": f"{date} 15:00:00",
        "season": year if month >= 7 else year - 1,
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


def write_kaggle_files(kaggle_dir: Path, games: list[dict], lineups: list[dict], shots: list[dict]) -> None:
    """The three files of the Kaggle dataset the Understat build reads. Empty lists write headers only."""
    headers = {
        "general_game_stats.csv": list(kaggle_game(1, date="2024-08-17", home="A", away="B")),
        "lineup_stats.csv": list(kaggle_lineup(1, 1, "A")),
        "game_events.csv": list(kaggle_shot(1, 1, xg=0.1)),
    }
    kaggle_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("general_game_stats.csv", games), ("lineup_stats.csv", lineups), ("game_events.csv", shots)):
        out = io.StringIO()
        writer = csv.DictWriter(out, headers[name])
        writer.writeheader()
        writer.writerows(rows)
        (kaggle_dir / name).write_text(out.getvalue(), encoding="utf-8")
