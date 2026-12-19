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
