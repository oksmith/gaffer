"""Writes small `fetch-data`-shaped snapshots (bootstrap, element summaries and fixtures) for the history tests."""

from datetime import datetime, timedelta
from pathlib import Path

from gaffer import storage
from support.vaastav_files import player_names

TEAMS = [{"id": 1, "name": "Arsenal"}, {"id": 2, "name": "Burnley"}]
# The teams `arsenal_v_burnley`'s players are at; any other player is at Arsenal unless given one.
_ELEMENT_TEAMS = {10: 1, 20: 2}


def history_row(element: int, *, fixture: int, gameweek: int, opponent: int, home: bool, **stats: object) -> dict:
    """One entry of an element-summary's history, typed as the FPL API sends it (decimals as strings)."""
    row: dict[str, object] = {
        "element": element,
        "fixture": fixture,
        "round": gameweek,
        "kickoff_time": "2026-08-21T19:00:00Z",
        "opponent_team": opponent,
        "was_home": home,
        "team_h_score": 2,
        "team_a_score": 1,
        "value": 55,
        "influence": "0.0",
        "creativity": "0.0",
        "threat": "0.0",
        "ict_index": "0.0",
        "expected_goals": "0.00",
        "expected_assists": "0.00",
        "expected_goal_involvements": "0.00",
        "expected_goals_conceded": "0.00",
    }
    for column in (
        "minutes",
        "starts",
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
        "defensive_contribution",
        "tackles",
        "recoveries",
        "clearances_blocks_interceptions",
    ):
        row[column] = 0
    return row | stats


def arsenal_v_burnley(fixture: int, gameweek: int, **stats: object) -> list[dict]:
    """Arsenal's player 10 at home to Burnley's player 20, as live history rows."""
    return [
        history_row(10, fixture=fixture, gameweek=gameweek, opponent=2, home=True, **stats),
        history_row(20, fixture=fixture, gameweek=gameweek, opponent=1, home=False, **stats),
    ]


def fixture(
    fixture_id: int, gameweek: int | None, *, home: int, away: int, difficulties: tuple[int, int] = (3, 3)
) -> dict:
    """One entry of fixtures.json; `gameweek` is None for a postponed fixture not yet rearranged.

    `difficulties` are the (home, away) sides' ratings.
    """
    return {
        "id": fixture_id,
        "event": gameweek,
        "team_h": home,
        "team_a": away,
        "kickoff_time": None if gameweek is None else "2026-09-20T14:00:00Z",
        "team_h_difficulty": difficulties[0],
        "team_a_difficulty": difficulties[1],
    }


def write_snapshot(
    raw_dir: Path,
    history: list[dict],
    *,
    checked_gameweeks: tuple[int, ...] = (1, 2, 3),
    gameweeks: tuple[int, ...] = (1, 2, 3),
    first_deadline: str = "2026-08-21T17:30:00Z",
    element_types: dict[int, int] | None = None,
    element_teams: dict[int, int] | None = None,
    names: dict[int, tuple[str, str, str]] | None = None,
    fixtures: list[dict] | None = None,
    fetched_at: str = "2026-12-01T12:00:00Z",
) -> None:
    """A bootstrap, element summaries, fixtures and fetch report like `fetch-data` saves, for `gameweeks`.

    Gameweek deadlines are a week apart from `first_deadline`. `names` gives an element's
    (first_name, second_name, web_name).
    """
    first = datetime.fromisoformat(first_deadline)
    elements = sorted(
        {row["element"] for row in history} | set(element_types or {}) | set(element_teams or {}) | set(names or {})
    )
    types = element_types or {}
    teams = _ELEMENT_TEAMS | (element_teams or {})
    bootstrap = {
        "elements": [
            {
                "id": e,
                "code": 1000 + e,
                "element_type": types.get(e, 3),
                **player_names(e, names),
                "team": teams.get(e, 1),
            }
            for e in elements
        ],
        "teams": TEAMS,
        "events": [
            {
                "id": gameweek,
                "deadline_time": (first + timedelta(weeks=gameweek - 1)).isoformat().replace("+00:00", "Z"),
                "data_checked": gameweek in checked_gameweeks,
            }
            for gameweek in gameweeks
        ],
    }
    summaries = {e: {"history": [row for row in history if row["element"] == e]} for e in elements}
    storage.save_raw("bootstrap", bootstrap, raw_dir)
    storage.save_raw("element_summaries", summaries, raw_dir)
    storage.save_raw("fixtures", fixtures or [], raw_dir)
    storage.save_raw("fetch_report", {"fetched_at": fetched_at, "n_ok": len(elements), "failed_ids": []}, raw_dir)
