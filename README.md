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

Each run also archives the bootstrap and fixtures, gzipped, to
`data/snapshots/{fetched_at}/`, because `data/raw/` is overwritten every time and a
snapshot from before a deadline is the only record of what was known then (injury news,
chance of playing, prices, the schedule). To archive just those two (2 requests, about a
second), e.g. right before a deadline:

```bash
uv run snapshot
```

Snapshots are never overwritten. `data/` isn't backed up anywhere, so the archive exists only
on this disk.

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

Build the Understat table, which `backtest` and `predict` need (writes
`data/historical/understat/player_matches.parquet`). Its two archives are downloaded by hand;
`src/gaffer/history/README.md` says how:

```bash
uv run build-understat
```

Backtest a predictor over every season (writes `data/predictions/`; see
`src/gaffer/evaluation/README.md`). The live season comes from `fetch-data`'s snapshot, so
run `fetch-data` first:

```bash
uv run backtest --predictor rolling-points
```

Score saved predictions, side by side, on the train, validate and test seasons:

```bash
uv run score rolling-points rolling-points-3
```

Predict the next gameweek from the latest snapshot (writes
`data/predictions/upcoming/{predictor}/{fetched_at}.parquet`, and never overwrites a run, so
take a fresh snapshot with `fetch-data` before predicting again):

```bash
uv run predict --predictor rolling-points
```
