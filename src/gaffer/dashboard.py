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
        DISPLAY_COLUMNS,
        MINUTES_SLIDER_STEP,
        TABLE_PAGE_SIZE,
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
def _(ALL_POSITIONS, MINUTES_SLIDER_STEP, mo, players):
    position_dropdown = mo.ui.dropdown(
        options=[ALL_POSITIONS, *sorted(players["position"].drop_nulls().unique().to_list())],
        value=ALL_POSITIONS,
        label="Position",
    )
    min_minutes_slider = mo.ui.slider(
        start=0,
        stop=int(players["minutes"].max() or 0),
        step=MINUTES_SLIDER_STEP,
        value=0,
        label="Minimum minutes played",
        show_value=True,
    )
    controls = mo.hstack([position_dropdown, min_minutes_slider])
    controls
    return min_minutes_slider, position_dropdown


@app.cell
def _(ALL_POSITIONS, min_minutes_slider, pl, players, position_dropdown):
    filtered = players
    if position_dropdown.value != ALL_POSITIONS:
        filtered = filtered.filter(pl.col("position") == position_dropdown.value)
    filtered = filtered.filter(pl.col("minutes") >= min_minutes_slider.value)
    return (filtered,)


@app.cell
def _(DISPLAY_COLUMNS, TABLE_PAGE_SIZE, filtered, mo):
    table = mo.ui.table(filtered.select(DISPLAY_COLUMNS), selection=None, page_size=TABLE_PAGE_SIZE)
    table
    return


if __name__ == "__main__":
    app.run()
