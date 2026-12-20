"""Matches Understat's players and matches to FPL's, giving each Understat row its FPL `code` and `fixture_id`.

Names alone aren't safe: Understat's "Emerson" is FPL's Emerson Royal, not its Emerson Palmieri.
So a player is matched to the FPL player who played in every one of their matches and shares a
word of their name.
"""

import re
import unicodedata
from collections import defaultdict
from collections.abc import Mapping

import polars as pl

# Understat player ids whose FPL `code` the rule can't find, resolved by hand. The build names any
# player who needs adding.
CODE_OVERRIDES: dict[int, int] = {
    # Evan Ferguson
    10177: 487117,
}

_FIXTURE_KEY = ["season", "home_team", "away_team"]
# Letters that Unicode doesn't treat as an accented version of a plain one.
_PLAIN_LETTERS = str.maketrans(
    {"ø": "o", "ł": "l", "đ": "d", "ð": "d", "þ": "th", "ß": "ss", "æ": "ae", "œ": "oe", "ı": "i"}
)


def match_to_fpl(
    player_matches: pl.DataFrame,
    *,
    player_fixtures: pl.DataFrame,
    player_seasons: pl.DataFrame,
    overrides: Mapping[int, int] = CODE_OVERRIDES,
) -> pl.DataFrame:
    """Understat's `player_matches` with FPL's `fixture_id` and `code`, from its per-fixture and players tables.

    Where several FPL players fit, the one with exactly the same name words is taken.

    Raises
    ------
    ValueError
        If a match has no FPL fixture, or any player has no single FPL player, shares one with
        another Understat player, or has an override who played in none of their matches.
    """
    fixtures = player_fixtures.with_columns(
        pl.when("is_home").then("team_name").otherwise("opponent_name").alias("home_team"),
        pl.when("is_home").then("opponent_name").otherwise("team_name").alias("away_team"),
    )
    rows = player_matches.join(
        fixtures.select(*_FIXTURE_KEY, "fixture_id").unique(), on=_FIXTURE_KEY, how="left", validate="m:1"
    )
    without_fixture = rows.filter(pl.col("fixture_id").is_null())
    if not without_fixture.is_empty():
        raise ValueError(f"no FPL fixture for Understat matches {sorted(set(without_fixture['match_id']))}")

    codes = _match_players(
        rows, played=player_fixtures.filter(pl.col("minutes") > 0), player_seasons=player_seasons, overrides=overrides
    )
    return rows.with_columns(pl.col("understat_id").replace_strict(codes, return_dtype=pl.Int64).alias("code"))


def _match_players(
    rows: pl.DataFrame, *, played: pl.DataFrame, player_seasons: pl.DataFrame, overrides: Mapping[int, int]
) -> dict[int, int]:
    """Each understat_id's FPL code."""
    fpl_names: dict[int, str] = {}
    fpl_words: defaultdict[int, set[frozenset[str]]] = defaultdict(set)
    for code, first, second, web in player_seasons.select("code", "first_name", "second_name", "web_name").iter_rows():
        fpl_names[code] = f"{first} {second}"
        fpl_words[code] |= {_name_words(f"{first} {second}"), _name_words(web)}

    # How many of each Understat player's matches each FPL player played in, most first.
    shared: defaultdict[int, dict[int, int]] = defaultdict(dict)
    pairs = rows.join(played.select("season", "fixture_id", "code"), on=["season", "fixture_id"])
    counts = pairs.group_by("understat_id", "code").len().sort("len", "code", descending=[True, False])
    for understat_id, code, count in counts.iter_rows():
        shared[understat_id][code] = count

    codes: dict[int, int] = {}
    problems: list[str] = []
    labels: dict[int, str] = {}
    players = rows.group_by("understat_id").agg(pl.col("player_name").last(), pl.len()).sort("understat_id")
    for understat_id, name, matches in players.iter_rows():
        labels[understat_id] = f"{understat_id} {name}"
        label = f"{labels[understat_id]} ({matches} matches)"
        if understat_id in overrides:
            code = overrides[understat_id]
            if code in shared[understat_id]:
                codes[understat_id] = code
            else:
                problems.append(f"{label}: override {code} played in none of them")
            continue
        words = _name_words(name)
        named = [code for code in shared[understat_id] if any(words & fpl for fpl in fpl_words[code])]
        fits = [code for code in named if shared[understat_id][code] == matches]
        if len(fits) > 1:
            fits = [code for code in fits if words in fpl_words[code]] or fits
        if len(fits) == 1:
            codes[understat_id] = fits[0]
        elif fits:
            problems.append(f"{label}: several match: {', '.join(f'{code} {fpl_names[code]}' for code in fits)}")
        else:
            closest = f"{named[0]} {fpl_names[named[0]]} ({shared[understat_id][named[0]]})" if named else "none"
            problems.append(f"{label}: no match; closest {closest}")

    claims: defaultdict[int, list[str]] = defaultdict(list)
    for understat_id, code in codes.items():
        claims[code].append(labels[understat_id])
    problems.extend(
        f"{code} {fpl_names[code]}: claimed by {', '.join(claimants)}"
        for code, claimants in claims.items()
        if len(claimants) > 1
    )
    if problems:
        listed = "\n".join(problems)
        raise ValueError(f"cannot match these players to FPL's; resolve them in CODE_OVERRIDES:\n{listed}")
    return codes


def _name_words(name: str) -> frozenset[str]:
    """A name's words in lower case, without accents or punctuation."""
    decomposed = unicodedata.normalize("NFKD", name.lower().translate(_PLAIN_LETTERS))
    plain = "".join(letter for letter in decomposed if not unicodedata.combining(letter))
    return frozenset(re.findall(r"[a-z]+", plain))
