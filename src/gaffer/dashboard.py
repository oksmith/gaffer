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

    # FPL's own traffic-light flags: "a" is fully available. "d" (doubtful) is yellow.
    # "i"/"s"/"u"/"n" (injured/suspended/left the club/ineligible) are all shown red.
    RED_STATUSES = frozenset({"i", "s", "u", "n"})
    YELLOW_STATUSES = frozenset({"d"})

    DISPLAY_COLUMNS = [
        "name",
        "team_short",
        "position",
        "price",
        "minutes",
        "total_points",
        "xg_per_90",
        "xa_per_90",
        "xgi_per_90",
        "defcon_per_90",
    ]
    return (
        ALL_POSITIONS,
        DEFAULT_MIN_MINUTES,
        DISPLAY_COLUMNS,
        MINUTES_SLIDER_STEP,
        PRICE_FORMAT,
        RED_STATUSES,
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
    return (players,)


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
    players,
    position_dropdown,
):
    filtered = players
    if position_dropdown.value != ALL_POSITIONS:
        filtered = filtered.filter(pl.col("position") == position_dropdown.value)
    filtered = filtered.filter(pl.col("minutes") >= min_minutes_slider.value)
    if hide_red_checkbox.value:
        filtered = filtered.filter(~pl.col("status").is_in(RED_STATUSES))
    if hide_yellow_checkbox.value:
        filtered = filtered.filter(~pl.col("status").is_in(YELLOW_STATUSES))
    return (filtered,)


@app.cell
def _(DISPLAY_COLUMNS, PRICE_FORMAT, TABLE_PAGE_SIZE, filtered, mo):
    table = mo.ui.table(
        filtered.select(DISPLAY_COLUMNS),
        selection=None,
        page_size=TABLE_PAGE_SIZE,
        format_mapping={"price": PRICE_FORMAT},
    )
    table
    return


if __name__ == "__main__":
    app.run()
