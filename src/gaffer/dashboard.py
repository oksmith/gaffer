import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import polars as pl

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

    # FPL's own traffic-light flags: "a" is fully available. "d" (doubtful) is yellow.
    # "i"/"s"/"u"/"n" (injured/suspended/left the club/ineligible) are all shown red.
    RED_STATUSES = frozenset({"i", "s", "u", "n"})
    YELLOW_STATUSES = frozenset({"d"})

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
        "defcon_per_90",
    ]
    FORM_STAT_COLUMNS = [
        "form_fixtures",
        "form_minutes",
        "form_starts",
        "form_60_plus",
        "form_points",
        "form_xg_per_90",
        "form_xa_per_90",
        "form_xgi_per_90",
        "form_defcon_per_90",
    ]
    return (
        ALL_POSITIONS,
        DEFAULT_FORM_WINDOW,
        DEFAULT_MIN_MINUTES,
        FORM_STATS,
        FORM_STAT_COLUMNS,
        IDENTITY_COLUMNS,
        MAX_FORM_WINDOW,
        MINUTES_SLIDER_STEP,
        MIN_FORM_WINDOW,
        PRICE_FORMAT,
        RED_STATUSES,
        SEASON_STATS,
        SEASON_STAT_COLUMNS,
        TABLE_PAGE_SIZE,
        YELLOW_STATUSES,
        mo,
        pl,
        transform,
    )


@app.cell
def _(mo):
    mo.md("""
    # gaffer — player table
    """)
    return


@app.cell
def _(transform):
    players = transform.load_players()
    player_history = transform.load_player_history()
    return player_history, players


@app.cell
def _(DEFAULT_FORM_WINDOW, FORM_STATS, MAX_FORM_WINDOW, MIN_FORM_WINDOW, SEASON_STATS, mo):
    stats_radio = mo.ui.radio(options=[FORM_STATS, SEASON_STATS], value=FORM_STATS, label="Stats", inline=True)
    form_window_slider = mo.ui.slider(
        start=MIN_FORM_WINDOW,
        stop=MAX_FORM_WINDOW,
        value=DEFAULT_FORM_WINDOW,
        label="Form window (last N fixtures)",
        show_value=True,
    )
    view_controls = mo.hstack([stats_radio, form_window_slider], justify="start")
    view_controls
    return form_window_slider, stats_radio


@app.cell
def _(form_window_slider, player_history, players, transform):
    form = transform.build_form(player_history, last_n=form_window_slider.value)
    # Left join so a player with no fixture history yet stays in the table with null form stats.
    players_with_form = players.join(form, left_on="id", right_on="player_id", how="left")
    return (players_with_form,)


@app.cell
def _(ALL_POSITIONS, DEFAULT_MIN_MINUTES, MINUTES_SLIDER_STEP, mo, players):
    position_dropdown = mo.ui.dropdown(
        options=[ALL_POSITIONS, *sorted(players["position"].drop_nulls().unique().to_list())],
        value=ALL_POSITIONS,
        label="Position",
    )
    minutes_max = int(players["minutes"].max() or 0)
    # DEFAULT_MIN_MINUTES itself would be out of bounds early in a season, before anyone's
    # reached 270 minutes. Falling back to the current max (rather than 0) would silently turn
    # the default into "players tied for the most minutes played" - an unintentionally harsh
    # filter - so fall back to 0 (show everyone) instead.
    default_min_minutes = DEFAULT_MIN_MINUTES if minutes_max >= DEFAULT_MIN_MINUTES else 0
    min_minutes_slider = mo.ui.slider(
        start=0,
        stop=minutes_max,
        step=MINUTES_SLIDER_STEP,
        value=default_min_minutes,
        label="Minimum minutes played",
        show_value=True,
    )
    hide_red_checkbox = mo.ui.checkbox(value=True, label="Hide red-flagged (injured/suspended/left club)")
    hide_yellow_checkbox = mo.ui.checkbox(value=False, label="Hide yellow-flagged (doubtful)")
    controls = mo.hstack([position_dropdown, min_minutes_slider, hide_red_checkbox, hide_yellow_checkbox])
    controls
    return hide_red_checkbox, hide_yellow_checkbox, min_minutes_slider, position_dropdown


@app.cell
def _(
    ALL_POSITIONS,
    RED_STATUSES,
    YELLOW_STATUSES,
    hide_red_checkbox,
    hide_yellow_checkbox,
    min_minutes_slider,
    pl,
    players_with_form,
    position_dropdown,
):
    filtered = players_with_form
    if position_dropdown.value != ALL_POSITIONS:
        filtered = filtered.filter(pl.col("position") == position_dropdown.value)
    filtered = filtered.filter(pl.col("minutes") >= min_minutes_slider.value)
    if hide_red_checkbox.value:
        filtered = filtered.filter(~pl.col("status").is_in(RED_STATUSES))
    if hide_yellow_checkbox.value:
        filtered = filtered.filter(~pl.col("status").is_in(YELLOW_STATUSES))
    return (filtered,)


@app.cell
def _(
    FORM_STATS,
    FORM_STAT_COLUMNS,
    IDENTITY_COLUMNS,
    PRICE_FORMAT,
    SEASON_STAT_COLUMNS,
    TABLE_PAGE_SIZE,
    filtered,
    mo,
    stats_radio,
):
    stat_columns = FORM_STAT_COLUMNS if stats_radio.value == FORM_STATS else SEASON_STAT_COLUMNS
    table = mo.ui.table(
        filtered.select(IDENTITY_COLUMNS + stat_columns),
        selection=None,
        page_size=TABLE_PAGE_SIZE,
        format_mapping={"price": PRICE_FORMAT},
    )
    table
    return


if __name__ == "__main__":
    app.run()
