"""Builds one table of one row per Understat player per Premier League match, from two archives of Understat.

Understat itself has been offline since November 2026, so the table is built once by
`build-understat` from two copies saved before then, and stored as Parquet:

- vaastav's copy (`fetch-understat-history`): one file per player, each the player's whole
  career in every league. Complete for players still around in 2021-22 or later; 2024-25
  stops at GW31.
- A Kaggle dataset (KAGGLE_DATASET): Understat's match line-ups and shots for every league,
  complete for the Premier League from 2014-15 to 2023-24.

Where both have a player's match they agree, and vaastav's row is kept; Kaggle fills the rest.
"""

import html
import io
import logging
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from gaffer import storage
from gaffer.config import FPL_HISTORY_DIR, UNDERSTAT_KAGGLE_DIR, UNDERSTAT_PLAYER_MATCHES_PATH, UNDERSTAT_VAASTAV_DIR
from gaffer.history.files import read_csv
from gaffer.history.fixtures import load_team_names
from gaffer.history.vaastav import SEASONS, UNDERSTAT_SEASONS, VaastavSource

logger = logging.getLogger(__name__)

KAGGLE_DATASET = "codytipton/player-stats-per-game-understat"
_KAGGLE_URL = f"https://www.kaggle.com/datasets/{KAGGLE_DATASET}"
_KAGGLE_LEAGUE = "EPL"
_KAGGLE_PENALTY = "Penalty"
_KAGGLE_GOAL = "Goal"

# vaastav's player files: one row per match of the player's career.
_VAASTAV_DTYPES: dict[str, pl.DataType] = {
    "goals": pl.Int64(),
    "shots": pl.Int64(),
    "xG": pl.Float64(),
    "time": pl.Int64(),
    "position": pl.String(),
    "h_team": pl.String(),
    "a_team": pl.String(),
    "h_goals": pl.Int64(),
    "a_goals": pl.Int64(),
    "date": pl.Date(),
    "id": pl.Int64(),
    # The year the season started: 2024 is 2024-25.
    "season": pl.Int64(),
    "xA": pl.Float64(),
    "assists": pl.Int64(),
    "key_passes": pl.Int64(),
    "npg": pl.Int64(),
    "npxG": pl.Float64(),
    "xGChain": pl.Float64(),
    "xGBuildup": pl.Float64(),
}
# The Kaggle dataset's files: one row per match, per player per match, and per shot.
_KAGGLE_GAME_DTYPES: dict[str, pl.DataType] = {
    "id": pl.Int64(),
    "date": pl.String(),
    "season": pl.Int64(),
    "h_goals": pl.Int64(),
    "a_goals": pl.Int64(),
    "team_h": pl.String(),
    "team_a": pl.String(),
    "league": pl.String(),
}
_KAGGLE_LINEUP_DTYPES: dict[str, pl.DataType] = {
    "match_id": pl.Int64(),
    "goals": pl.Int64(),
    "shots": pl.Int64(),
    "xG": pl.Float64(),
    "time": pl.Int64(),
    "player_id": pl.Int64(),
    "position": pl.String(),
    "player": pl.String(),
    "key_passes": pl.Int64(),
    "assists": pl.Int64(),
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
_KEY = ["understat_id", "id"]
# Where both sources have a player's match, these must agree: counts exactly, and the
# expected stats within _SHARED_TOLERANCE (the copies differ by float rounding, at most 0.00001).
_SHARED_COUNTS = ["time", "goals", "assists", "shots", "key_passes", "npg"]
_SHARED_EXPECTED = ["xG", "xA", "npxG", "xGChain", "xGBuildup"]
_SHARED_TOLERANCE = 1e-4
_RENAMES = {
    "id": "match_id",
    "h_goals": "home_goals",
    "a_goals": "away_goals",
    "time": "minutes",
    "xG": "xg",
    "npxG": "npxg",
    "xA": "xa",
    "xGChain": "xg_chain",
    "xGBuildup": "xg_buildup",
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
    """The Understat table `build-understat` saved: one row per player per Premier League match, 2016-17 to 2024-25.

    Its Parquet metadata records what it was built from (`vaastav_commit`, `kaggle_dataset`, `built_at`).
    """
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run `uv run build-understat`")
    return pl.read_parquet(path)


def build_understat(
    vaastav_dir: Path = UNDERSTAT_VAASTAV_DIR,
    kaggle_dir: Path = UNDERSTAT_KAGGLE_DIR,
    history_dir: Path = FPL_HISTORY_DIR,
    path: Path = UNDERSTAT_PLAYER_MATCHES_PATH,
) -> Path:
    """Build the Understat table from both archives and save it to `path`, recording its sources in the file."""
    table = build_understat_player_matches(vaastav_dir, kaggle_dir, history_dir)
    vaastav = VaastavSource.model_validate(storage.load_raw("source", vaastav_dir))
    metadata = {
        "vaastav_repository": vaastav.repository,
        "vaastav_commit": vaastav.commit,
        "kaggle_dataset": KAGGLE_DATASET,
        "kaggle_url": _KAGGLE_URL,
        "built_at": datetime.now(UTC).isoformat(),
    }
    parquet = io.BytesIO()
    table.write_parquet(parquet, metadata=metadata)
    return storage.save_file(path, parquet.getvalue())


def build_understat_player_matches(vaastav_dir: Path, kaggle_dir: Path, history_dir: Path) -> pl.DataFrame:
    """One row per Understat player per Premier League match, for the seasons gaffer knows, keyed on (understat_id, match_id).

    vaastav's row is kept where both archives have a player's match; Kaggle fills the rest. Team
    names are FPL's, and a match is kept when both teams were in FPL that season. `history_dir` is
    FPL's history, for each season's teams.

    Raises
    ------
    FileNotFoundError
        If a vaastav season folder or a Kaggle file is missing.
    ValueError
        If there are no vaastav player files, a cell doesn't parse, the archives disagree on a
        shared player-match, or a Premier League match is against a team missing from
        UNDERSTAT_TEAM_NAMES.
    """
    vaastav = _read_vaastav(vaastav_dir)
    kaggle = _read_kaggle(kaggle_dir)
    _check_shared_rows_agree(vaastav, kaggle)

    combined = pl.concat([vaastav, kaggle.join(vaastav, on=_KEY, how="anti")])
    known = combined.with_columns(_gaffer_season()).filter(pl.col("season").is_in(SEASONS))
    seasons = sorted(known.get_column("season").unique())
    tables = [
        _premier_league(known.filter(pl.col("season") == season), season, load_team_names(history_dir, season))
        for season in seasons
    ]
    return (
        pl.concat(tables)
        .rename(_RENAMES)
        .select(UNDERSTAT_PLAYER_MATCHES_SCHEMA)
        .sort("season", "date", "match_id", "understat_id")
    )


def _read_vaastav(vaastav_dir: Path) -> pl.DataFrame:
    """Every player file's rows, the latest folder's where a player's match is in several."""
    frames = []
    for folder in UNDERSTAT_SEASONS:
        folder_dir = vaastav_dir / folder
        if not folder_dir.is_dir():
            raise FileNotFoundError(f"{folder_dir} is missing; run `uv run fetch-understat-history`")
        frames.extend(_read_player_file(path, folder) for path in sorted(folder_dir.glob("*.csv")))
    if not frames:
        raise ValueError(f"no Understat player files in {vaastav_dir}; run `uv run fetch-understat-history`")
    return (
        pl.concat(frames)
        .sort("folder")
        .unique(_KEY, keep="last", maintain_order=True)
        .drop("folder")
        .with_columns(pl.lit("vaastav").alias("source"))
    )


def _read_player_file(path: Path, folder: str) -> pl.DataFrame:
    """A player file's rows, with the player's id and name from the file name, `{Name}_{understat_id}.csv`."""
    name, _, understat_id = path.stem.rpartition("_")
    rows = read_csv(path.read_text(encoding="utf-8"), label=f"{folder}/{path.name}", dtypes=_VAASTAV_DTYPES)
    return rows.with_columns(
        pl.lit(folder).alias("folder"),
        pl.lit(int(understat_id), pl.Int64).alias("understat_id"),
        # Understat saves apostrophes as the HTML entity &#039;, and vaastav saved spaces as underscores.
        pl.lit(html.unescape(name).replace("_", " ")).alias("player_name"),
    )


def _read_kaggle(kaggle_dir: Path) -> pl.DataFrame:
    """The Kaggle dataset's Premier League line-ups, in vaastav's columns, with npg and npxG from its shots.

    The line-ups have no non-penalty stats, so they're rebuilt: goals and xG less the player's
    penalty goals and penalty xG in that match.
    """
    games = _read_kaggle_file(kaggle_dir, "general_game_stats.csv", _KAGGLE_GAME_DTYPES).filter(
        pl.col("league") == _KAGGLE_LEAGUE
    )
    lineups = _read_kaggle_file(kaggle_dir, "lineup_stats.csv", _KAGGLE_LINEUP_DTYPES).unique()
    penalties = (
        _read_kaggle_file(kaggle_dir, "game_events.csv", _KAGGLE_SHOT_DTYPES)
        .filter(pl.col("situation") == _KAGGLE_PENALTY)
        .group_by("player_id", "match_id")
        .agg(
            pl.col("xG").sum().alias("penalty_xg"),
            (pl.col("result") == _KAGGLE_GOAL).sum().cast(pl.Int64).alias("penalty_goals"),
        )
    )
    rows = (
        lineups.join(games.rename({"id": "match_id"}), on="match_id")
        .join(penalties, on=["player_id", "match_id"], how="left")
        .with_columns(pl.col("penalty_xg").fill_null(0.0), pl.col("penalty_goals").fill_null(0))
    )
    duplicated = rows.filter(pl.struct("player_id", "match_id").is_duplicated())
    if not duplicated.is_empty():
        raise ValueError(f"Kaggle line-ups have conflicting rows for {duplicated.height} Premier League player-matches")
    return rows.select(
        *(pl.col(column) for column in ("goals", "shots", "xG", "time", "position")),
        pl.col("team_h").alias("h_team"),
        pl.col("team_a").alias("a_team"),
        "h_goals",
        "a_goals",
        pl.col("date").str.slice(0, 10).str.to_date().alias("date"),
        pl.col("match_id").alias("id"),
        "season",
        "xA",
        "assists",
        "key_passes",
        (pl.col("goals") - pl.col("penalty_goals")).alias("npg"),
        (pl.col("xG") - pl.col("penalty_xg")).alias("npxG"),
        "xGChain",
        "xGBuildup",
        pl.col("player_id").alias("understat_id"),
        pl.col("player").map_elements(html.unescape, return_dtype=pl.String).alias("player_name"),
        pl.lit("kaggle").alias("source"),
    )


def _read_kaggle_file(kaggle_dir: Path, name: str, dtypes: dict[str, pl.DataType]) -> pl.DataFrame:
    path = kaggle_dir / name
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; download {KAGGLE_DATASET} from Kaggle ({_KAGGLE_URL})")
    return read_csv(path.read_text(encoding="utf-8"), label=f"kaggle/{name}", dtypes=dtypes)


def _check_shared_rows_agree(vaastav: pl.DataFrame, kaggle: pl.DataFrame) -> None:
    """Raise if the archives disagree on any player-match both have, rebuilt non-penalty stats included."""
    shared = vaastav.join(kaggle, on=_KEY, suffix="_kaggle")
    differs = {
        **{column: pl.col(column) != pl.col(f"{column}_kaggle") for column in _SHARED_COUNTS},
        **{
            column: (pl.col(column) - pl.col(f"{column}_kaggle")).abs() > _SHARED_TOLERANCE
            for column in _SHARED_EXPECTED
        },
    }
    columns = [column for column, expression in differs.items() if shared.select(expression.any()).item()]
    if columns:
        rows = shared.filter(pl.any_horizontal(differs.values())).height
        raise ValueError(f"Kaggle and vaastav disagree on {rows} shared player-matches, in {columns}")


def _gaffer_season() -> pl.Expr:
    """Understat's season, the year it started (2024), as gaffer's ("2024-25")."""
    start = pl.col("season")
    return pl.concat_str(start.cast(pl.String), pl.lit("-"), ((start + 1) % 100).cast(pl.String).str.zfill(2)).alias(
        "season"
    )


def _premier_league(rows: pl.DataFrame, season: str, team_names: pl.DataFrame) -> pl.DataFrame:
    """The rows whose teams were both in FPL in `season`, with FPL's team names.

    Understat has no cup competitions and no matches between leagues, so a match with one
    Premier League team is a Premier League match: if the other team is unknown, the map is missing it.
    """
    in_season = team_names.get_column("team_name").implode()
    home = pl.col("h_team").replace_strict(UNDERSTAT_TEAM_NAMES, default=None)
    away = pl.col("a_team").replace_strict(UNDERSTAT_TEAM_NAMES, default=None)
    named = rows.with_columns(home.alias("home_team"), away.alias("away_team")).with_columns(
        pl.col("home_team").is_in(in_season).fill_null(False).alias("home_in_league"),
        pl.col("away_team").is_in(in_season).fill_null(False).alias("away_in_league"),
    )
    half_known = named.filter(pl.col("home_in_league") != pl.col("away_in_league"))
    if not half_known.is_empty():
        unknown = half_known.select(
            pl.when(pl.col("home_in_league")).then(pl.col("a_team")).otherwise(pl.col("h_team"))
        ).to_series()
        raise ValueError(f"{season}: Premier League matches against unknown teams {sorted(set(unknown))}")
    return named.filter(pl.col("home_in_league") & pl.col("away_in_league"))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    path = build_understat()
    table = load_understat_player_matches(path)
    counts = dict(table.group_by("source").len().iter_rows())
    logger.info(f"wrote {table.height} player-matches to {path} ({counts})")
