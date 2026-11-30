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
uv run marimo run src/gaffer/dashboard.py
```

To edit the dashboard itself rather than just view it, use `marimo edit` instead of `marimo run`.
