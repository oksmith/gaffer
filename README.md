# gaffer
FPL analytics dashboard

## Running

Install dependencies:

```bash
uv sync
```

Fetch live data from the FPL API (writes JSON snapshots to `data/raw/`):

```bash
uv run fetch-data
```

Start the dashboard (run `fetch-data` first, or there's nothing in `data/raw/` to load):

```bash
uv run dashboard
```

This runs `marimo run src/gaffer/dashboard.py`, and passes on any extra options, e.g.
`uv run dashboard --port 8080`. To edit the dashboard itself rather than just view it, run
`uv run marimo edit src/gaffer/dashboard.py`.

## Historical data and backtests

Download past seasons' FPL data (writes to `data/historical/fpl/`; see
`src/gaffer/history/README.md`):

```bash
uv run fetch-history
```

Backtest a predictor over every season (writes `data/predictions/`; see
`src/gaffer/evaluation/README.md`). The live season comes from `fetch-data`'s snapshot, so
run `fetch-data` first:

```bash
uv run backtest --predictor rolling-points
```
