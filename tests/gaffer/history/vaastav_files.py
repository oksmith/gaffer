"""Writes small vaastav-shaped CSV files for the history tests."""

import csv
import io
from pathlib import Path

TEAMS = {1: "Arsenal", 2: "Burnley", 3: "Chelsea"}
COUNT_COLUMNS = (
    "minutes",
    "total_points",
    "goals_scored",
    "assists",
    "clean_sheets",
    "goals_conceded",
    "own_goals",
    "penalties_saved",
    "penalties_missed",
    "yellow_cards",
    "red_cards",
    "saves",
    "bonus",
    "bps",
    "selected",
    "transfers_in",
    "transfers_out",
    "transfers_balance",
)


def player_row(element: int, *, fixture: int, gameweek: int, opponent: int, home: bool, **stats: object) -> dict:
    row: dict[str, object] = {
        "name": f"Player {element}",
        "element": element,
        "fixture": fixture,
        "GW": gameweek,
        "round": gameweek,
        "kickoff_time": "2024-08-17T14:00:00Z",
        "opponent_team": opponent,
        "was_home": home,
        "team_h_score": 2,
        "team_a_score": 1,
        "value": 55,
    }
    for column in COUNT_COLUMNS:
        row[column] = 0
    for column in ("influence", "creativity", "threat", "ict_index"):
        row[column] = "0.0"
    return row | stats


def match(fixture: int, gameweek: int, *, home: tuple[int, int], away: tuple[int, int], **stats: object) -> list[dict]:
    """One row for each side of a fixture: `home` and `away` are (team, element)."""
    (home_team, home_element), (away_team, away_element) = home, away
    return [
        player_row(home_element, fixture=fixture, gameweek=gameweek, opponent=away_team, home=True, **stats),
        player_row(away_element, fixture=fixture, gameweek=gameweek, opponent=home_team, home=False, **stats),
    ]


def write_csv(path: Path, rows: list[dict], *, encoding: str = "utf-8") -> None:
    columns = list(dict.fromkeys(column for row in rows for column in row))
    out = io.StringIO()
    writer = csv.DictWriter(out, columns)
    writer.writeheader()
    writer.writerows(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(out.getvalue().encode(encoding))


def write_season(
    history_dir: Path,
    season: str,
    gameweek_rows: list[dict],
    *,
    element_types: dict[int, int] | None = None,
    with_teams_file: bool = True,
    encoding: str = "utf-8",
) -> None:
    elements = sorted({row["element"] for row in gameweek_rows})
    types = element_types or {}
    players = [
        {"id": e, "code": 1000 + e, "element_type": types.get(e, 3), "web_name": f"Web {e}", "team": 1}
        for e in elements
    ]
    season_dir = history_dir / season
    write_csv(season_dir / "gws" / "merged_gw.csv", gameweek_rows, encoding=encoding)
    write_csv(season_dir / "players_raw.csv", players)
    if with_teams_file:
        write_csv(season_dir / "teams.csv", [{"id": i, "name": n, "short_name": n[:3]} for i, n in TEAMS.items()])


def write_team_list(history_dir: Path, season: str, teams: dict[int, str] = TEAMS) -> None:
    rows = [{"season": season, "team": i, "team_name": n} for i, n in teams.items()]
    write_csv(history_dir / "master_team_list.csv", rows)
