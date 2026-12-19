"""Loads vaastav's copy of Understat into one table of one row per Understat player per Premier League match."""

import html
from pathlib import Path

import polars as pl

from gaffer.config import FPL_HISTORY_DIR, UNDERSTAT_HISTORY_DIR
from gaffer.history.files import read_csv
from gaffer.history.fixtures import load_team_names
from gaffer.history.vaastav import SEASONS, UNDERSTAT_SEASONS

# Each player file is one player's whole Understat career, in every league Understat covers.
_FILE_DTYPES: dict[str, pl.DataType] = {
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
_SOURCE = "vaastav"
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


def load_understat_player_matches(
    understat_dir: Path = UNDERSTAT_HISTORY_DIR, history_dir: Path = FPL_HISTORY_DIR
) -> pl.DataFrame:
    """One row per Understat player per Premier League match, for the seasons gaffer knows, keyed on (understat_id, match_id).

    A player's career appears in every folder they have a file in; the latest folder wins. Team
    names are FPL's, and a match is kept when both teams were in FPL that season. `history_dir`
    is FPL's history, for each season's teams.

    Raises
    ------
    FileNotFoundError
        If a season folder hasn't been downloaded.
    ValueError
        If there are no player files, a cell doesn't parse, or a Premier League match is against a team missing from
        UNDERSTAT_TEAM_NAMES.
    """
    frames = []
    for folder in UNDERSTAT_SEASONS:
        folder_dir = understat_dir / folder
        if not folder_dir.is_dir():
            raise FileNotFoundError(f"{folder_dir} is missing; run `uv run fetch-understat-history`")
        frames.extend(_read_player_file(path, folder) for path in sorted(folder_dir.glob("*.csv")))
    if not frames:
        raise ValueError(f"no Understat player files in {understat_dir}; run `uv run fetch-understat-history`")

    latest = pl.concat(frames).sort("folder").unique(["understat_id", "id"], keep="last", maintain_order=True)
    known = latest.with_columns(_gaffer_season()).filter(pl.col("season").is_in(SEASONS))
    seasons = sorted(known.get_column("season").unique())
    tables = [
        _premier_league(known.filter(pl.col("season") == season), season, load_team_names(history_dir, season))
        for season in seasons
    ]
    return (
        pl.concat(tables)
        .rename(_RENAMES)
        .with_columns(pl.lit(_SOURCE).alias("source"))
        .select(UNDERSTAT_PLAYER_MATCHES_SCHEMA)
        .sort("season", "date", "match_id", "understat_id")
    )


def _read_player_file(path: Path, folder: str) -> pl.DataFrame:
    """A player file's rows, with the player's id and name from the file name, `{Name}_{understat_id}.csv`."""
    name, _, understat_id = path.stem.rpartition("_")
    rows = read_csv(path.read_text(encoding="utf-8"), label=f"{folder}/{path.name}", dtypes=_FILE_DTYPES)
    return rows.with_columns(
        pl.lit(folder).alias("folder"),
        pl.lit(int(understat_id), pl.Int64).alias("understat_id"),
        # vaastav saved apostrophes as the HTML entity &#039;, and spaces as underscores.
        pl.lit(html.unescape(name).replace("_", " ")).alias("player_name"),
    )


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
