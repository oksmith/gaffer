"""Builds one table of one row per Understat player per Premier League match, from two archives of Understat.

Understat itself has been offline since November 2026, so the table is built once by
`build-understat` from two copies saved before then, and stored as Parquet:

- A Kaggle dataset (KAGGLE_URL) for 2016-17.
- xGTables (XGTABLES_URL) for 2017-18 to 2025-26.

Both hold Understat's own match line-ups and shots, with its player and match ids.
`understat_check` compares the result with a third copy, vaastav's.
"""

import html
import io
import logging
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from gaffer import storage
from gaffer.config import FPL_HISTORY_DIR, UNDERSTAT_KAGGLE_DIR, UNDERSTAT_PLAYER_MATCHES_PATH, UNDERSTAT_XGTABLES_DIR
from gaffer.history.files import read_csv
from gaffer.history.fixtures import load_player_fixtures
from gaffer.history.players import load_player_seasons
from gaffer.history.understat_matching import match_to_fpl

logger = logging.getLogger(__name__)

KAGGLE_URL = "https://www.kaggle.com/datasets/codytipton/player-stats-per-game-understat"
XGTABLES_URL = "https://www.xgtables.io/history/epl"
_KAGGLE_SEASON = "2016-17"
_XGTABLES_SEASONS = (
    "2017-18",
    "2018-19",
    "2019-20",
    "2020-21",
    "2021-22",
    "2022-23",
    "2023-24",
    "2024-25",
    "2025-26",
)
_KAGGLE_LEAGUE = "EPL"
_PENALTY = "Penalty"
_GOAL = "Goal"

# Both archives' files: one row per match, per player per match, and per shot.
_KAGGLE_MATCH_DTYPES: dict[str, pl.DataType] = {
    "id": pl.Int64(),
    "date": pl.String(),
    # The year the season started: 2016 is 2016-17.
    "season": pl.Int64(),
    "h_goals": pl.Int64(),
    "a_goals": pl.Int64(),
    "team_h": pl.String(),
    "team_a": pl.String(),
    "league": pl.String(),
}
_KAGGLE_LINEUP_DTYPES: dict[str, pl.DataType] = {
    "match_id": pl.Int64(),
    "player_id": pl.Int64(),
    "player": pl.String(),
    "position": pl.String(),
    "time": pl.Int64(),
    "goals": pl.Int64(),
    "shots": pl.Int64(),
    "key_passes": pl.Int64(),
    "assists": pl.Int64(),
    "xG": pl.Float64(),
    "xA": pl.Float64(),
    "xGChain": pl.Float64(),
    "xGBuildup": pl.Float64(),
}
_KAGGLE_SHOT_DTYPES: dict[str, pl.DataType] = {
    "match_id": pl.Int64(),
    "player_id": pl.Int64(),
    "xG": pl.Float64(),
    "situation": pl.String(),
    "result": pl.String(),
}
_XGTABLES_MATCH_DTYPES: dict[str, pl.DataType] = {
    "understat_id": pl.Int64(),
    "date": pl.Date(),
    "home": pl.String(),
    "away": pl.String(),
    # "2-1"
    "score": pl.String(),
}
_XGTABLES_LINEUP_DTYPES: dict[str, pl.DataType] = {
    "understat_id": pl.Int64(),
    "player_id": pl.Int64(),
    "player": pl.String(),
    "position": pl.String(),
    "minutes": pl.Int64(),
    "goals": pl.Int64(),
    "shots": pl.Int64(),
    "key_passes": pl.Int64(),
    "assists": pl.Int64(),
    "xg": pl.Float64(),
    "xa": pl.Float64(),
    "xg_chain": pl.Float64(),
    "xg_buildup": pl.Float64(),
}
_XGTABLES_SHOT_DTYPES: dict[str, pl.DataType] = {
    "understat_id": pl.Int64(),
    "player_id": pl.Int64(),
    "understat_xg": pl.Float64(),
    "situation": pl.String(),
    "result": pl.String(),
}
# Understat's name for each team FPL has had since 2016-17, mapped to FPL's.
UNDERSTAT_TEAM_NAMES = {
    "Arsenal": "Arsenal",
    "Aston Villa": "Aston Villa",
    "Bournemouth": "Bournemouth",
    "Brentford": "Brentford",
    "Brighton": "Brighton",
    "Burnley": "Burnley",
    "Cardiff": "Cardiff",
    "Chelsea": "Chelsea",
    "Crystal Palace": "Crystal Palace",
    "Everton": "Everton",
    "Fulham": "Fulham",
    "Huddersfield": "Huddersfield",
    "Hull": "Hull",
    "Ipswich": "Ipswich",
    "Leeds": "Leeds",
    "Leicester": "Leicester",
    "Liverpool": "Liverpool",
    "Luton": "Luton",
    "Manchester City": "Man City",
    "Manchester United": "Man Utd",
    "Middlesbrough": "Middlesbrough",
    "Newcastle United": "Newcastle",
    "Norwich": "Norwich",
    "Nottingham Forest": "Nott'm Forest",
    "Sheffield United": "Sheffield Utd",
    "Southampton": "Southampton",
    "Stoke": "Stoke",
    "Sunderland": "Sunderland",
    "Swansea": "Swansea",
    "Tottenham": "Spurs",
    "Watford": "Watford",
    "West Bromwich Albion": "West Brom",
    "West Ham": "West Ham",
    "Wolverhampton Wanderers": "Wolves",
}
UNDERSTAT_PLAYER_MATCHES_SCHEMA = [
    "season",
    "date",
    "match_id",
    "understat_id",
    "player_name",
    "home_team",
    "away_team",
    "home_goals",
    "away_goals",
    "minutes",
    "position",
    "goals",
    "xg",
    "npg",
    "npxg",
    "xa",
    "assists",
    "shots",
    "key_passes",
    "xg_chain",
    "xg_buildup",
    "source",
]


def load_understat_player_matches(path: Path = UNDERSTAT_PLAYER_MATCHES_PATH) -> pl.DataFrame:
    """The Understat table `build-understat` saved: one row per player per Premier League match, 2016-17 to 2025-26.

    `season`, `fixture_id` and `code` are FPL's, and join it to the per-fixture table.
    Its Parquet metadata records what it was built from (`kaggle_url`, `xgtables_url`, `built_at`).
    """
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run `uv run build-understat`")
    return pl.read_parquet(path)


def build_understat(
    *,
    kaggle_dir: Path = UNDERSTAT_KAGGLE_DIR,
    xgtables_dir: Path = UNDERSTAT_XGTABLES_DIR,
    history_dir: Path = FPL_HISTORY_DIR,
    path: Path = UNDERSTAT_PLAYER_MATCHES_PATH,
    xgtables_seasons: tuple[str, ...] = _XGTABLES_SEASONS,
) -> Path:
    """Build the Understat table from both archives, match it to FPL's history, and save it to `path`.

    The file's metadata records the archives. Nothing is saved if any player can't be matched.
    """
    player_matches = build_understat_player_matches(
        kaggle_dir=kaggle_dir, xgtables_dir=xgtables_dir, xgtables_seasons=xgtables_seasons
    )
    seasons = (_KAGGLE_SEASON, *xgtables_seasons)
    table = match_to_fpl(
        player_matches,
        player_fixtures=load_player_fixtures(history_dir, seasons),
        player_seasons=load_player_seasons(history_dir, seasons),
    )
    metadata = {
        "kaggle_url": KAGGLE_URL,
        "xgtables_url": XGTABLES_URL,
        "built_at": datetime.now(UTC).isoformat(),
    }
    parquet = io.BytesIO()
    table.write_parquet(parquet, metadata=metadata)
    return storage.save_file(path, parquet.getvalue())


def build_understat_player_matches(
    *, kaggle_dir: Path, xgtables_dir: Path, xgtables_seasons: tuple[str, ...] = _XGTABLES_SEASONS
) -> pl.DataFrame:
    """One row per Understat player per Premier League match, keyed on (understat_id, match_id), with FPL's team names.

    Raises
    ------
    FileNotFoundError
        If one of the archives' files is missing.
    ValueError
        If a cell doesn't parse, or a season has no matches, a match with no players, a match with
        shots but no xG, a player twice in a match, or a team missing from UNDERSTAT_TEAM_NAMES.
    """
    seasons = [_read_kaggle_season(kaggle_dir)]
    seasons.extend(_read_xgtables_season(xgtables_dir, season) for season in xgtables_seasons)
    return pl.concat(seasons).sort("season", "date", "match_id", "understat_id")


def _read_kaggle_season(kaggle_dir: Path) -> pl.DataFrame:
    def read(name: str, dtypes: Mapping[str, pl.DataType]) -> pl.DataFrame:
        return _read_archive_file(kaggle_dir / name, label=f"kaggle/{name}", url=KAGGLE_URL, dtypes=dtypes)

    matches = read("general_game_stats.csv", _KAGGLE_MATCH_DTYPES).filter(
        pl.col("league") == _KAGGLE_LEAGUE, pl.col("season") == _start_year(_KAGGLE_SEASON)
    )
    lineups = read("lineup_stats.csv", _KAGGLE_LINEUP_DTYPES)
    shots = read("game_events.csv", _KAGGLE_SHOT_DTYPES)
    return _player_matches(
        matches.select(
            pl.col("id").alias("match_id"),
            pl.col("date").str.slice(0, len("2016-08-13")).str.to_date(),
            pl.col("team_h").alias("home_team"),
            pl.col("team_a").alias("away_team"),
            pl.col("h_goals").alias("home_goals"),
            pl.col("a_goals").alias("away_goals"),
        ),
        lineups.rename(
            {
                "player_id": "understat_id",
                "player": "player_name",
                "time": "minutes",
                "xG": "xg",
                "xA": "xa",
                "xGChain": "xg_chain",
                "xGBuildup": "xg_buildup",
            }
        ),
        shots.rename({"player_id": "understat_id", "xG": "xg"}),
        season=_KAGGLE_SEASON,
        source="kaggle",
    )


def _read_xgtables_season(xgtables_dir: Path, season: str) -> pl.DataFrame:
    def read(name: str, dtypes: Mapping[str, pl.DataType]) -> pl.DataFrame:
        file = f"{_start_year(season)}/{name}"
        return _read_archive_file(
            xgtables_dir / file, label=f"xgtables/{file}", url=f"{XGTABLES_URL}/{file}", dtypes=dtypes
        )

    matches = read("fixtures.csv", _XGTABLES_MATCH_DTYPES)
    lineups = read("appearances.csv", _XGTABLES_LINEUP_DTYPES)
    shots = read("shots.csv", _XGTABLES_SHOT_DTYPES)
    goals = pl.col("score").str.split("-").list
    # xGTables calls Understat's match id `understat_id`, and its player id `player_id`.
    ids = {"understat_id": "match_id", "player_id": "understat_id"}
    return _player_matches(
        matches.select(
            pl.col("understat_id").alias("match_id"),
            "date",
            pl.col("home").alias("home_team"),
            pl.col("away").alias("away_team"),
            goals.get(0).cast(pl.Int64).alias("home_goals"),
            goals.get(1).cast(pl.Int64).alias("away_goals"),
        ),
        lineups.rename({**ids, "player": "player_name"}),
        shots.rename({**ids, "understat_xg": "xg"}),
        season=season,
        source="xgtables",
    )


def _read_archive_file(path: Path, *, label: str, url: str, dtypes: Mapping[str, pl.DataType]) -> pl.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; download it from {url}")
    return read_csv(path.read_text(encoding="utf-8"), label=label, dtypes=dtypes)


def _player_matches(
    matches: pl.DataFrame, lineups: pl.DataFrame, shots: pl.DataFrame, *, season: str, source: str
) -> pl.DataFrame:
    """A season's table, from its matches and the line-ups and shots in them.

    Neither archive's line-ups have non-penalty stats, so they're worked out from the shots: goals
    and xG less the player's penalty goals and penalty xG in that match.
    """
    if matches.is_empty():
        raise ValueError(f"{season}: no matches")
    unknown = {*matches["home_team"], *matches["away_team"]} - UNDERSTAT_TEAM_NAMES.keys()
    if unknown:
        raise ValueError(f"{season}: unknown teams {sorted(unknown)}")
    without_players = matches.join(lineups, on="match_id", how="anti")
    if not without_players.is_empty():
        raise ValueError(f"{season}: matches with no players: {sorted(without_players['match_id'])}")

    penalties = (
        shots.filter(pl.col("situation") == _PENALTY)
        .group_by("understat_id", "match_id")
        .agg(
            pl.col("xg").sum().alias("penalty_xg"),
            (pl.col("result") == _GOAL).sum().cast(pl.Int64).alias("penalty_goals"),
        )
    )
    rows = (
        lineups.join(matches, on="match_id")
        .join(penalties, on=["understat_id", "match_id"], how="left")
        .with_columns(
            pl.lit(season).alias("season"),
            pl.lit(source).alias("source"),
            # Understat saves apostrophes as the HTML entity &#039;.
            pl.col("player_name").map_elements(html.unescape, return_dtype=pl.String),
            pl.col("home_team", "away_team").replace_strict(UNDERSTAT_TEAM_NAMES),
            (pl.col("goals") - pl.col("penalty_goals").fill_null(0)).alias("npg"),
            (pl.col("xg") - pl.col("penalty_xg").fill_null(0.0)).alias("npxg"),
        )
        .select(UNDERSTAT_PLAYER_MATCHES_SCHEMA)
    )
    repeated = rows.filter(pl.struct("understat_id", "match_id").is_duplicated())
    if not repeated.is_empty():
        raise ValueError(f"{season}: players twice in a match: {sorted(set(repeated['player_name']))}")
    without_xg = matches_with_shots_but_no_xg(rows)
    if without_xg:
        raise ValueError(f"{season}: matches with shots but no xG: {without_xg}")
    return rows


def matches_with_shots_but_no_xg(player_matches: pl.DataFrame) -> list[int]:
    """The ids of matches copied before Understat had worked out their xG, so every player's is 0."""
    totals = player_matches.group_by("match_id").agg(pl.col("shots").sum(), pl.col("xg").sum())
    return sorted(totals.filter(pl.col("shots") > 0, pl.col("xg") == 0)["match_id"])


def _start_year(season: str) -> int:
    """The year a season started, which is how Understat names it: 2024 for "2024-25"."""
    return int(season[:4])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    path = build_understat()
    table = load_understat_player_matches(path)
    counts = dict(table.group_by("source").len().iter_rows())
    players = table.get_column("understat_id").n_unique()
    logger.info(f"wrote {table.height} player-matches to {path} ({counts}), {players} players all matched to FPL data successfully")
