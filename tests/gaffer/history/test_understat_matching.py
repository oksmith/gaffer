import polars as pl
import pytest

from gaffer.history.understat_matching import match_to_fpl

_SEASON = "2024-25"
# Every match is (home, away), and its FPL fixture id is its place in this list.
_MATCHES = [("Arsenal", "Spurs"), ("Spurs", "Arsenal"), ("Arsenal", "Wolves")]


def _understat(*players: tuple[int, str, list[int]]) -> pl.DataFrame:
    """Understat rows for (understat_id, name, matches played), numbering match n as 100 + n."""
    return pl.DataFrame(
        [
            {
                "season": _SEASON,
                "match_id": 100 + played,
                "understat_id": understat_id,
                "player_name": name,
                "home_team": _MATCHES[played][0],
                "away_team": _MATCHES[played][1],
            }
            for understat_id, name, matches in players
            for played in matches
        ]
    )


def _fixtures(*players: tuple[int, list[int]], benched: tuple[tuple[int, int], ...] = ()) -> pl.DataFrame:
    """FPL's rows for (code, fixtures played), plus (code, fixture) rows with 0 minutes. Everyone is at home."""
    played = [(code, fixture, 90) for code, fixtures in players for fixture in fixtures]
    unused = [(code, fixture, 0) for code, fixture in benched]
    return pl.DataFrame(
        [
            {
                "season": _SEASON,
                "fixture_id": fixture,
                "code": code,
                "team_name": _MATCHES[fixture][0],
                "opponent_name": _MATCHES[fixture][1],
                "is_home": True,
                "minutes": minutes,
            }
            for code, fixture, minutes in played + unused
        ]
    )


def _names(*players: tuple[int, str, str, str]) -> pl.DataFrame:
    """FPL's (code, first_name, second_name, web_name)."""
    return pl.DataFrame(players, schema=["code", "first_name", "second_name", "web_name"], orient="row")


def _codes(
    understat: pl.DataFrame, fixtures: pl.DataFrame, names: pl.DataFrame, overrides: dict[int, int] | None = None
) -> dict[int, int]:
    """The code each understat_id was given."""
    matched = match_to_fpl(understat, player_fixtures=fixtures, player_seasons=names, overrides=overrides or {})
    return dict(matched.select("understat_id", "code").unique().iter_rows())


def test_each_row_gains_its_fixture_and_code() -> None:
    matched = match_to_fpl(
        _understat((7, "Bukayo Saka", [0, 2])),
        player_fixtures=_fixtures((70, [0, 2])),
        player_seasons=_names((70, "Bukayo", "Saka", "Saka")),
        overrides={},
    )

    assert matched.select("match_id", "fixture_id", "code").sort("match_id").rows() == [(100, 0, 70), (102, 2, 70)]


def test_an_away_players_fixture_is_found() -> None:
    fixtures = _fixtures((70, [0])).with_columns(
        pl.lit(False).alias("is_home"), pl.lit("Spurs").alias("team_name"), pl.lit("Arsenal").alias("opponent_name")
    )

    assert _codes(_understat((7, "Heung-Min Son", [0])), fixtures, _names((70, "Heung-Min", "Son", "Son"))) == {7: 70}


@pytest.mark.parametrize(
    ("understat_name", "fpl_name"),
    [
        ("Son Heung-Min", ("Heung-Min", "Son", "Son")),
        ("Martin Odegaard", ("Martin", "Ødegaard", "Ødegaard")),
        ("Franck Zambo", ("André-Frank", "Zambo Anguissa", "Anguissa")),
        ("Jorginho", ("Jorge Luiz", "Frello Filho", "Jorginho")),
    ],
)
def test_names_match_on_any_shared_word_ignoring_accents(understat_name: str, fpl_name: tuple[str, str, str]) -> None:
    assert _codes(_understat((7, understat_name, [0])), _fixtures((70, [0])), _names((70, *fpl_name))) == {7: 70}


def test_the_player_who_played_in_every_match_beats_an_exact_name_who_did_not() -> None:
    understat = _understat((7, "Emerson", [0, 1]))
    fixtures = _fixtures((70, [0]), (71, [0, 1]))
    names = _names((70, "Emerson", "Palmieri", "Emerson"), (71, "Emerson", "Leite de Souza", "Emerson Royal"))

    assert _codes(understat, fixtures, names) == {7: 71}


def test_the_exact_name_settles_several_candidates() -> None:
    understat = _understat((7, "Harry Amass", [0]))
    names = _names((70, "Harry", "Winks", "Winks"), (71, "Harry", "Amass", "Amass"))

    assert _codes(understat, _fixtures((70, [0]), (71, [0])), names) == {7: 71}


def test_an_override_matches_a_player_fpl_has_on_the_bench() -> None:
    understat = _understat((7, "Evan Ferguson", [0, 1]))
    fixtures = _fixtures((70, [1]), (71, [0]), benched=((70, 0),))
    names = _names((70, "Evan", "Ferguson", "Ferguson"), (71, "Lewis", "Dunk", "Dunk"))

    assert _codes(understat, fixtures, names, overrides={7: 70}) == {7: 70}


def test_every_unmatched_player_is_named_with_the_closest_candidate() -> None:
    understat = _understat((7, "Evan Ferguson", [0, 1]), (8, "Bukayo Saka", [0]))
    fixtures = _fixtures((70, [1]), (71, [0]))
    names = _names((70, "Evan", "Ferguson", "Ferguson"), (71, "Lewis", "Dunk", "Dunk"))

    with pytest.raises(ValueError, match="CODE_OVERRIDES") as error:
        _codes(understat, fixtures, names)

    assert "7 Evan Ferguson (2 matches): no match; closest 70 Evan Ferguson (1)" in str(error.value)
    assert "8 Bukayo Saka (1 matches): no match; closest none" in str(error.value)


def test_an_ambiguous_player_raises_naming_the_candidates() -> None:
    names = _names((70, "Harry", "Winks", "Winks"), (71, "Harry", "Kane", "Kane"))

    with pytest.raises(ValueError, match=r"7 Harry \(1 matches\): several match: 70 Harry Winks, 71 Harry Kane"):
        _codes(_understat((7, "Harry", [0])), _fixtures((70, [0]), (71, [0])), names)


def test_two_players_given_the_same_code_raise() -> None:
    understat = _understat((7, "Ben White", [0]), (8, "Benjamin White", [0]))

    with pytest.raises(ValueError, match=r"70 Ben White: claimed by 7 Ben White, 8 Benjamin White"):
        _codes(understat, _fixtures((70, [0])), _names((70, "Ben", "White", "White")))


def test_an_override_to_someone_who_never_played_with_them_raises() -> None:
    understat = _understat((7, "Evan Ferguson", [0]))

    with pytest.raises(ValueError, match=r"7 Evan Ferguson \(1 matches\): override 99 played in none of them"):
        _codes(understat, _fixtures((70, [0])), _names((70, "Evan", "Ferguson", "Ferguson")), overrides={7: 99})


def test_an_understat_match_fpl_does_not_have_raises() -> None:
    with pytest.raises(ValueError, match=r"no FPL fixture for Understat matches \[101\]"):
        _codes(_understat((7, "Bukayo Saka", [0, 1])), _fixtures((70, [0])), _names((70, "Bukayo", "Saka", "Saka")))
