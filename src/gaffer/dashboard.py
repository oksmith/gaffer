import marimo

__generated_with = "0.24.0"
app = marimo.App(width="full", app_title="FPL Dashboard")

with app.setup:
    from datetime import datetime
    from typing import TypedDict
    from zoneinfo import ZoneInfo

    import marimo as mo
    import polars as pl
    from pydantic import BaseModel, NonNegativeInt

    from gaffer import transform

    ALL_POSITIONS = "All"
    TABLE_PAGE_SIZE = 25
    MINUTES_SLIDER_STEP = 90  # one full match
    DEFAULT_MIN_MINUTES = 270  # three full matches
    PRICE_FORMAT = "{:.1f}"  # FPL prices are always whole tenths
    MIN_FORM_WINDOW = 1
    MAX_FORM_WINDOW = 8
    DEFAULT_FORM_WINDOW = 5
    SEASON_STATS = "Season"
    FORM_STATS = "Last N fixtures"
    FORM_COLUMN_PREFIX = "form_"  # dropped for display; the Stats toggle already says which view is shown
    DISPLAY_NAMES = {"team_short": "team"}
    TEAM_COLUMN_WIDTH = 60  # pixels; enough for a three-letter team code
    POSITION_COLUMN_WIDTH = 80  # pixels
    DIFFICULTY_COLUMN_WIDTH = 100  # pixels; the values are single digits
    DEFAULT_HIDDEN_COLUMNS = ["xgi_w_per_90", "60_plus"]  # display names; still one click away
    DEFAULT_SORT_COLUMN = "xg_per_90"  # the display name, which is the same in both stats views
    PLAYERS_TAB = "Players"
    PLANNER_TAB = "Fixture planner"
    FIXTURES_TAB = "Fixtures"
    MIN_PLANNER_GAMEWEEKS = 1
    MAX_PLANNER_GAMEWEEKS = 8
    DEFAULT_PLANNER_GAMEWEEKS = 5
    PLANNER_NON_GAMEWEEK_COLUMNS = ["team_short", "average_difficulty", "games"]
    AVERAGE_DIFFICULTY_FORMAT = "{:.2f}"

    # FPL's own traffic-light flags: "a" is fully available. "d" (doubtful) is yellow.
    # "i"/"s"/"u"/"n" (injured/suspended/left the club/ineligible) are all shown red.
    RED_STATUSES = frozenset({"i", "s", "u", "n"})
    YELLOW_STATUSES = frozenset({"d"})

    # FPL fixture difficulty: blues for easy (1-3), reds for hard (4-5). 3 is the most common rating
    # and counts as a fine fixture, so it's a pale blue that still reads as a coloured cell, not grey.
    # 1 is as deep as dark text allows, and 5 a little lighter but still dark. Blue and red stay
    # distinct with red-green colour blindness, and dark text keeps at least 4.5:1 contrast on every
    # colour, so cells read the same in light and dark themes. 0 is a double gameweek whose easier
    # fixture is a 1; it shares 1's colour because both are rare.
    DIFFICULTY_COLOURS = {0: "#4190ea", 1: "#4190ea", 2: "#6aa6ea", 3: "#dcecfc", 4: "#f9c4c4", 5: "#eb6f71"}
    FIXTURE_TEXT_COLOUR = "#1f1f1f"

    # All timestamps on the dashboard are in UK time, as the Premier League and FPL show them.
    # FPL stores kickoff times in UTC.
    UK_TIMEZONE = ZoneInfo("Europe/London")
    KICKOFF_FORMAT = "%a %d %b %H:%M"  # e.g. "Sat 12 Dec 15:00"
    UNSCHEDULED_KICKOFF = "TBC"
    FIXTURE_DIFFICULTY_COLUMNS = ["home_difficulty", "away_difficulty"]

    IDENTITY_COLUMNS = [
        "name",
        "team_short",
        "position",
        "price",
    ]
    SEASON_STAT_COLUMNS = [
        "minutes",
        "total_points",
        "xg_per_90",
        "xa_per_90",
        "xgi_per_90",
        "xgi_w_per_90",
        "defcon_per_90",
    ]
    FORM_STAT_COLUMNS = [
        "form_minutes",
        "form_60_plus",
        "form_points",
        "form_xg_per_90",
        "form_xa_per_90",
        "form_xgi_per_90",
        "form_xgi_w_per_90",
        "form_defcon_per_90",
    ]


@app.class_definition
class PlayerFilters(BaseModel, frozen=True, extra="forbid"):
    """What the table's filter controls are set to. A nailed-starter minimum of 0 means off."""

    position: str
    min_minutes: NonNegativeInt
    hide_red: bool
    hide_yellow: bool
    min_starts: NonNegativeInt
    min_60_plus: NonNegativeInt


@app.class_definition
class FixtureCell(TypedDict):
    """One fixture-strip cell, as the table hands it back: a plain dict."""

    label: str
    difficulty: int


@app.function
def filter_players(players: pl.DataFrame, filters: PlayerFilters) -> pl.DataFrame:
    """The players that pass every filter."""
    filtered = players
    if filters.position != ALL_POSITIONS:
        filtered = filtered.filter(pl.col("position") == filters.position)
    filtered = filtered.filter(pl.col("minutes") >= filters.min_minutes)
    if filters.hide_red:
        filtered = filtered.filter(~pl.col("status").is_in(RED_STATUSES))
    if filters.hide_yellow:
        filtered = filtered.filter(~pl.col("status").is_in(YELLOW_STATUSES))
    # Only filter when switched on, so players with no fixture history (null form stats) aren't dropped at 0.
    if filters.min_starts > 0:
        filtered = filtered.filter(pl.col("form_starts") >= filters.min_starts)
    if filters.min_60_plus > 0:
        filtered = filtered.filter(pl.col("form_60_plus") >= filters.min_60_plus)
    return filtered


@app.function
def default_min_minutes(minutes_max: int) -> int:
    """The minimum-minutes slider's starting value, given the most minutes anyone has played."""
    # DEFAULT_MIN_MINUTES itself would be out of bounds early in a season, before anyone's
    # reached 270 minutes. Falling back to the current max (rather than 0) would silently turn
    # the default into "players tied for the most minutes played" - an unintentionally harsh
    # filter - so fall back to 0 (show everyone) instead.
    return DEFAULT_MIN_MINUTES if minutes_max >= DEFAULT_MIN_MINUTES else 0


@app.function
def display_name(column: str) -> str:
    """The name a column is shown under in the table."""
    shortened = column.removeprefix(FORM_COLUMN_PREFIX)
    return DISPLAY_NAMES.get(shortened, shortened)


@app.function
def default_order(displayed: pl.DataFrame) -> pl.DataFrame:
    """The table's starting order: highest xG per 90 first, players without one last."""
    return displayed.sort(DEFAULT_SORT_COLUMN, descending=True, nulls_last=True, maintain_order=True)


@app.function
def hideable_columns(fixture_columns: list[str]) -> list[str]:
    """Every column either stats view can show, by display name, each once and in table order."""
    # Covering both views keeps the choices fixed, so flipping the Stats toggle doesn't clear them.
    columns = []
    for column in IDENTITY_COLUMNS + SEASON_STAT_COLUMNS + FORM_STAT_COLUMNS + fixture_columns:
        name = display_name(column)
        if name not in columns:
            columns.append(name)
    return columns


@app.function
def starting_hidden_columns(unhide_all_clicks: int) -> list[str]:
    """What the Hide columns box starts with: the defaults, or nothing once Unhide all has been clicked."""
    return list(DEFAULT_HIDDEN_COLUMNS) if unhide_all_clicks == 0 else []


@app.function
def columns_to_hide(selected: list[str], shown: list[str]) -> list[str]:
    """The selected columns the table is showing; marimo rejects hiding a column the table doesn't have."""
    return [column for column in selected if column in shown]


@app.function
def default_min_60_plus(form_window: int) -> int:
    """The 60+ slider's starting value: a nailed starter can miss one fixture in the window."""
    if form_window < 1:
        raise ValueError(f"form_window must be at least 1, got {form_window}")
    return form_window - 1


@app.function
def fixture_label(fixture: FixtureCell | None) -> str:
    """The text shown in a fixture-strip cell; blank for a blank gameweek."""
    return "" if fixture is None else fixture["label"]


@app.function
def fixture_style(fixture: FixtureCell | None) -> dict[str, str]:
    """CSS colouring a fixture-strip cell by its difficulty; unstyled for a blank gameweek."""
    return {} if fixture is None else difficulty_style(fixture["difficulty"])


@app.function
def difficulty_style(difficulty: int | None) -> dict[str, str]:
    """CSS colouring a cell by fixture difficulty; unstyled when there's no difficulty."""
    if difficulty is None:
        return {}
    if difficulty not in DIFFICULTY_COLOURS:
        raise ValueError(
            f"expected a fixture difficulty from {min(DIFFICULTY_COLOURS)} to {max(DIFFICULTY_COLOURS)}, got {difficulty}"
        )
    return {"backgroundColor": DIFFICULTY_COLOURS[difficulty], "color": FIXTURE_TEXT_COLOUR}


@app.function
def kickoff_label(kickoff: datetime | None) -> str:
    """A kickoff time as shown in UK time, or TBC when FPL hasn't scheduled one."""
    if kickoff is None:
        return UNSCHEDULED_KICKOFF
    if kickoff.tzinfo is None:
        raise ValueError(f"expected a timezone-aware kickoff time, got {kickoff}")
    return kickoff.astimezone(UK_TIMEZONE).strftime(KICKOFF_FORMAT)


@app.function
def fixture_hover(fixture: FixtureCell | None) -> str:
    """Tooltip giving a fixture's difficulty as a number, so it isn't shown by colour alone."""
    return "" if fixture is None else f"Difficulty {fixture['difficulty']} of {max(DIFFICULTY_COLOURS)}"


@app.cell
def _():
    mo.md("""
    # gaffer
    """)
    return


@app.cell
def _():
    fixture_strip = transform.load_fixture_strip()
    fixture_columns = [column for column in fixture_strip.columns if column != "team_id"]
    players = transform.load_players().join(fixture_strip, on="team_id", how="left")
    player_history = transform.load_player_history()
    next_fixtures = transform.load_next_gameweek_fixtures()
    team_fixtures = transform.load_team_fixtures()
    next_gameweek = transform.load_next_gameweek()
    return fixture_columns, next_fixtures, next_gameweek, player_history, players, team_fixtures


@app.cell
def _():
    stats_radio = mo.ui.radio(options=[FORM_STATS, SEASON_STATS], value=FORM_STATS, label="Stats", inline=True)
    form_window_slider = mo.ui.slider(
        start=MIN_FORM_WINDOW,
        stop=MAX_FORM_WINDOW,
        value=DEFAULT_FORM_WINDOW,
        label="Form window (last N fixtures)",
        show_value=True,
    )
    view_controls = mo.hstack([stats_radio, form_window_slider], justify="start")
    return form_window_slider, stats_radio, view_controls


@app.cell
def _(form_window_slider):
    # Bounded by the form window, since a player can't start more fixtures than the window holds.
    min_starts_slider = mo.ui.slider(
        start=0,
        stop=form_window_slider.value,
        value=0,
        label="Minimum starts in last N",
        show_value=True,
    )
    min_60_plus_slider = mo.ui.slider(
        start=0,
        stop=form_window_slider.value,
        value=default_min_60_plus(form_window_slider.value),
        label="Minimum 60+ minute appearances in last N",
        show_value=True,
    )
    nailed_controls = mo.hstack([min_starts_slider, min_60_plus_slider], justify="start")
    return min_60_plus_slider, min_starts_slider, nailed_controls


@app.cell
def _(form_window_slider, player_history, players):
    form = transform.build_form(player_history, last_n=form_window_slider.value)
    # Left join so a player with no fixture history yet stays in the table with null form stats.
    players_with_form = players.join(form, left_on="id", right_on="player_id", how="left")
    return (players_with_form,)


@app.cell
def _(players):
    position_dropdown = mo.ui.dropdown(
        options=[ALL_POSITIONS, *sorted(players["position"].drop_nulls().unique().to_list())],
        value=ALL_POSITIONS,
        label="Position",
    )
    minutes_max = int(players["minutes"].max() or 0)
    min_minutes_slider = mo.ui.slider(
        start=0,
        stop=minutes_max,
        step=MINUTES_SLIDER_STEP,
        value=default_min_minutes(minutes_max),
        label="Minimum minutes played",
        show_value=True,
    )
    hide_red_checkbox = mo.ui.checkbox(value=True, label="Hide red-flagged (injured/suspended/left club)")
    hide_yellow_checkbox = mo.ui.checkbox(value=False, label="Hide yellow-flagged (doubtful)")
    controls = mo.hstack([position_dropdown, min_minutes_slider, hide_red_checkbox, hide_yellow_checkbox])
    return controls, hide_red_checkbox, hide_yellow_checkbox, min_minutes_slider, position_dropdown


@app.cell
def _(
    hide_red_checkbox,
    hide_yellow_checkbox,
    min_60_plus_slider,
    min_minutes_slider,
    min_starts_slider,
    players_with_form,
    position_dropdown,
):
    filters = PlayerFilters(
        position=position_dropdown.value,
        min_minutes=min_minutes_slider.value,
        hide_red=hide_red_checkbox.value,
        hide_yellow=hide_yellow_checkbox.value,
        min_starts=min_starts_slider.value,
        min_60_plus=min_60_plus_slider.value,
    )
    filtered = filter_players(players_with_form, filters)
    return (filtered,)


@app.cell
def _():
    # Its value counts clicks, so the Hide columns cell can tell "never clicked" from "clicked".
    unhide_all_button = mo.ui.button(label="Unhide all columns", value=0, on_click=lambda clicks: clicks + 1)
    return (unhide_all_button,)


@app.cell
def _(fixture_columns, unhide_all_button):
    # Clicking Unhide all reruns this cell, which recreates the multiselect with nothing selected.
    # Nothing here depends on the filters, so hidden columns stay hidden while the filters change.
    hide_columns_select = mo.ui.multiselect(
        options=hideable_columns(fixture_columns),
        value=starting_hidden_columns(unhide_all_clicks=unhide_all_button.value),
        label="Hide columns",
    )
    column_controls = mo.hstack([hide_columns_select, unhide_all_button], justify="start")
    return column_controls, hide_columns_select


@app.cell
def _():
    _chips = " ".join(
        f'<span style="background:{colour};color:{FIXTURE_TEXT_COLOUR};padding:2px 8px;border-radius:4px">'
        f"{difficulty}</span>"
        for difficulty, colour in DIFFICULTY_COLOURS.items()
    )
    fixture_legend = mo.Html(
        "<p>Fixture difficulty (FPL, 1 easiest to 5 hardest; a double gameweek scores one below its easier "
        f"fixture, down to 0): {_chips}</p>"
    )
    return (fixture_legend,)


@app.cell
def _(filtered, fixture_columns, fixture_legend, hide_columns_select, stats_radio):
    stat_columns = FORM_STAT_COLUMNS if stats_radio.value == FORM_STATS else SEASON_STAT_COLUMNS
    displayed = default_order(filtered.select(IDENTITY_COLUMNS + stat_columns + fixture_columns).rename(display_name))

    # marimo calls these for every cell in the table. Only the fixture columns hold a FixtureCell.
    def _fixture_style(_row_id, column, fixture):
        return fixture_style(fixture) if column in fixture_columns else {}

    def _fixture_hover(_row_id, column, fixture):
        return fixture_hover(fixture) if column in fixture_columns else ""

    table = mo.ui.table(
        displayed,
        selection=None,
        page_size=TABLE_PAGE_SIZE,
        format_mapping={"price": PRICE_FORMAT} | {column: fixture_label for column in fixture_columns},
        column_widths={display_name("team_short"): TEAM_COLUMN_WIDTH, "position": POSITION_COLUMN_WIDTH},
        hidden_columns=columns_to_hide(selected=hide_columns_select.value, shown=displayed.columns),
        style_cell=_fixture_style,
        hover_template=_fixture_hover,
    )
    players_table = mo.vstack([fixture_legend, table])
    return (players_table,)


@app.cell
def _(fixture_legend, next_fixtures):
    # marimo calls this for every cell in the table. Only the difficulty columns hold a difficulty.
    def _difficulty_style(_row_id, column, difficulty):
        return difficulty_style(difficulty) if column in FIXTURE_DIFFICULTY_COLUMNS else {}

    fixtures_table = mo.ui.table(
        next_fixtures.drop("fixture_id"),
        selection=None,
        page_size=TABLE_PAGE_SIZE,
        format_mapping={"kickoff_time": kickoff_label},
        column_widths={column: DIFFICULTY_COLUMN_WIDTH for column in FIXTURE_DIFFICULTY_COLUMNS},
        style_cell=_difficulty_style,
    )
    fixtures_page = mo.vstack([mo.md("All timestamps are in UK time."), fixture_legend, fixtures_table])
    return (fixtures_page,)


@app.cell
def _():
    planner_window_slider = mo.ui.slider(
        start=MIN_PLANNER_GAMEWEEKS,
        stop=MAX_PLANNER_GAMEWEEKS,
        value=DEFAULT_PLANNER_GAMEWEEKS,
        label="Next N gameweeks",
        show_value=True,
    )
    return (planner_window_slider,)


@app.cell
def _(fixture_legend, next_gameweek, planner_window_slider, team_fixtures):
    fixture_planner = transform.build_fixture_planner(
        team_fixtures, first_gameweek=next_gameweek, gameweek_count=planner_window_slider.value
    )
    planner_gameweek_columns = [
        column for column in fixture_planner.columns if column not in PLANNER_NON_GAMEWEEK_COLUMNS
    ]

    # marimo calls these for every cell in the table. Only the gameweek columns hold a FixtureCell.
    def _planner_style(_row_id, column, fixture):
        return fixture_style(fixture) if column in planner_gameweek_columns else {}

    def _planner_hover(_row_id, column, fixture):
        return fixture_hover(fixture) if column in planner_gameweek_columns else ""

    planner_table = mo.ui.table(
        fixture_planner.rename(display_name),
        selection=None,
        page_size=TABLE_PAGE_SIZE,
        format_mapping={"average_difficulty": AVERAGE_DIFFICULTY_FORMAT}
        | {column: fixture_label for column in planner_gameweek_columns},
        column_widths={display_name("team_short"): TEAM_COLUMN_WIDTH},
        style_cell=_planner_style,
        hover_template=_planner_hover,
    )
    planner_page = mo.vstack([planner_window_slider, fixture_legend, planner_table])
    return (planner_page,)


@app.cell
def _():
    # Every widget change rebuilds the tabs below, and a rebuilt mo.ui.tabs starts on its first tab.
    # Keeping the selected tab in state means moving a slider doesn't jump back to Players.
    get_selected_tab, set_selected_tab = mo.state(PLAYERS_TAB)
    return get_selected_tab, set_selected_tab


@app.cell
def _(
    column_controls,
    controls,
    fixtures_page,
    get_selected_tab,
    nailed_controls,
    planner_page,
    players_table,
    set_selected_tab,
    view_controls,
):
    players_page = mo.vstack([view_controls, nailed_controls, controls, column_controls, players_table])
    mo.ui.tabs(
        {PLAYERS_TAB: players_page, PLANNER_TAB: planner_page, FIXTURES_TAB: fixtures_page},
        value=get_selected_tab(),
        on_change=set_selected_tab,
        lazy=True,
    )
    return


if __name__ == "__main__":
    app.run()
