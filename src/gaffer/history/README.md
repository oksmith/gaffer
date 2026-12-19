# gaffer.history

Historical FPL data for training and benchmarking, from 2016-17 to the live season.

## Getting the data

```bash
uv run fetch-history
```

This downloads vaastav's [Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League)
files (MIT licence) into the gitignored `data/historical/fpl/`, keeping vaastav's layout
(e.g. `2024-25/gws/merged_gw.csv`). Downloads are pinned to one vaastav commit,
`VAASTAV_COMMIT` in `vaastav.py`. `source.json` records which commit a folder came from,
and fetching into it from a different commit is refused. Files already on disk are skipped.

### Understat, from vaastav's copy

```bash
uv run fetch-understat-history
```

This downloads vaastav's Understat player files for 2021-22 to 2024-25 into
`data/historical/understat/vaastav/{season}/`: about 2,900 files, around 40 MB, 0.2 s apart.
Each season's folder is listed through GitHub's API at the same pinned commit. Only the
per-player files (`{Name}_{understat_id}.csv`) are downloaded; vaastav's team files and
season totals are left out. Like `fetch-history`, it skips files already on disk and records
the commit in `source.json`.

Each player file is that player's whole Understat career, in every league Understat covers.
Earlier vaastav seasons have no player files, and 2024-25 stops at GW31 (5 April 2025).

### Understat, from Kaggle

Kaggle's [codytipton/player-stats-per-game-understat](https://www.kaggle.com/datasets/codytipton/player-stats-per-game-understat)
is Understat's match line-ups, shots and matches for six leagues, 2014-15 to 2024-25. It
needs a Kaggle account, so it's downloaded by hand into
`data/historical/understat/kaggle/codytipton-player-stats-per-game/` (289 MB). The build
reads `general_game_stats.csv`, `lineup_stats.csv` and `game_events.csv`. Its Premier League
is complete for 2014-15 to 2023-24; 2024-25 stops on 29 September 2024.

### Building the Understat table

```bash
uv run build-understat
```

Understat itself has been offline since November 2026, so the two copies above are all there
is for now. Neither changes, so `build-understat` combines them once into
`data/historical/understat/player_matches.parquet` (about 2 MB, 2 seconds), and
`load_understat_player_matches()` reads that file. The file's Parquet metadata records what
it was built from: `vaastav_repository`, `vaastav_commit`, `kaggle_dataset`, `kaggle_url`
and `built_at`. Rebuilding overwrites it, so rebuild after changing `understat.py`.

## The tables

The FPL tables are built in memory from vaastav's files, by `fixtures.py`, `gameweeks.py`,
`schedule.py` and `players.py`; nothing is cached on disk. Loading every season takes well
under a second. The Understat table is the exception: it's built once, above.

```python
from gaffer.history.fixtures import load_player_fixtures
from gaffer.history.gameweeks import load_player_gameweeks

player_fixtures = load_player_fixtures()  # every season
player_gameweeks = load_player_gameweeks(seasons=("2024-25",))  # or just some
```

### The live season

`live.load_live_player_fixtures()` builds the live season's per-fixture table from
`fetch-data`'s snapshot in `data/raw/`, in the same schema, through the same rules. It
keeps only gameweeks FPL has marked `data_checked` (finished, with points and bonus
confirmed), and takes the season from GW1's deadline.

`load_player_gameweeks(live_raw_dir=RAW_DIR)` takes the live season from that snapshot
instead of vaastav, whose pinned copy stops earlier. Every other season still comes from
vaastav. `backtest` loads its tables this way.

### Checking the two sources agree

```bash
uv run check-drift
```

This compares vaastav's copy of the live season with the snapshot, on the gameweeks both
have. Every player-fixture must be in both, with the same minutes, goals, assists, bonus
and points; Opta xG and xA may differ by up to 0.01. It lists every difference and exits
with status 1 if there's any. A change where only bonus and points moved, by the same
amount, is named a bonus revision (FPL correcting itself) and doesn't fail the check.

### Per-fixture table: `fixtures.load_player_fixtures()`

**One row per player per played fixture.** Keyed on (`season`, `code`, `fixture_id`).
A player in a double gameweek has two rows for that gameweek; a player in a blank
gameweek has none.

Mohamed Salah in 2024-25 (a few of the 48 columns):

| season  | gameweek | fixture_id | kickoff_time            | code   | web_name | team_name | opponent_name | is_home | minutes | total_points | opta_xg | price |
|---------|----------|------------|-------------------------|--------|----------|-----------|---------------|---------|---------|--------------|---------|-------|
| 2024-25 | 14       | 139        | 2024-12-04 19:30:00 UTC | 118748 | M.Salah  | Liverpool | Newcastle     | false   | 90      | 18           | 0.68    | 13.2  |
| 2024-25 | 16       | 155        | 2024-12-14 15:00:00 UTC | 118748 | M.Salah  | Liverpool | Fulham        | true    | 90      | 5            | 0.22    | 13.4  |
| 2024-25 | 24       | 232        | 2025-02-01 15:00:00 UTC | 118748 | M.Salah  | Liverpool | Bournemouth   | false   | 87      | 16           | 0.88    | 13.7  |
| 2024-25 | 24       | 144        | 2025-02-12 19:30:00 UTC | 118748 | M.Salah  | Liverpool | Everton       | false   | 90      | 13           | 0.27    | 13.7  |

Liverpool blanked in GW15 (the Everton game was postponed), so there's no GW15 row. The
game was replayed in GW24, which made it a double: two rows.

What the columns hold:

- **Who and when:** `season`, `gameweek`, `fixture_id`, `kickoff_time` (UTC), `code`,
  `element`, `web_name`, `position` (GK/DEF/MID/FWD), `team_*`, `opponent_*`, `is_home`,
  and the score.
- **Stats:** FPL's per-fixture stats under FPL's names (`minutes`, `total_points`,
  `goals_scored`, `bps`, `ict_index`, ...), plus `price` in £m, ownership and transfers.
- **Stats only some seasons have** are null elsewhere:
  - `opta_xg`, `opta_xa`, `opta_xgi`, `opta_xgc` and `starts` exist from 2022-23.
  - `defcon` exists from 2025-26.
  - `tackles`, `recoveries` and `clearances_blocks_interceptions` exist for 2016-17 to
    2018-19 and from 2025-26.

### Per-gameweek table: `gameweeks.load_player_gameweeks()`

**One row per player per gameweek**, from the player's first fixture of the season to
the season's last gameweek. Keyed on (`season`, `code`, `gameweek`). This is the table
the prediction targets hang off.

- **A double gameweek** is one row: its fixtures' stats are summed, and
  `fixture_count` is 2.
- **A blank gameweek** is a row with `fixture_count` 0, and 0 points, 0 minutes and so
  on. A stat the season doesn't have stays null rather than becoming 0. Price, ownership
  and transfers are null, and the team carries over from the previous gameweek.
- Opponent, home/away and fixture ids are left out, because a double has two of each.
  Use the per-fixture table for anything that needs them.

The same player, gameweek by gameweek:

| season  | gameweek | code   | web_name | team_name | fixture_count | minutes | total_points | opta_xg | price | points_next_1 | points_next_3 | points_next_5 |
|---------|----------|--------|----------|-----------|---------------|---------|--------------|---------|-------|---------------|---------------|---------------|
| 2024-25 | 14       | 118748 | M.Salah  | Liverpool | 1             | 90      | 18           | 0.68    | 13.2  | 18            | 23            | 53            |
| 2024-25 | 15       | 118748 | M.Salah  | Liverpool | 0             | 0       | 0            | 0.0     | null  | 0             | 26            | 51            |
| 2024-25 | 16       | 118748 | M.Salah  | Liverpool | 1             | 90      | 5            | 0.22    | 13.4  | 5             | 35            | 58            |
| 2024-25 | 24       | 118748 | M.Salah  | Liverpool | 2             | 177     | 29           | 1.15    | 13.7  | 29            | 63            | 84            |
| 2024-25 | 37       | 118748 | M.Salah  | Liverpool | 1             | 90      | 2            | 0.83    | 13.6  | 2             | null          | null          |
| 2024-25 | 38       | 118748 | M.Salah  | Liverpool | 1             | 90      | 10           | 0.43    | 13.6  | 10            | null          | null          |

**Targets:** `points_next_n` is the points from this gameweek and the n − 1 after it,
counting a blank as 0. So GW14's `points_next_3` is 18 + 0 + 5 = 23. A target is null
when its window runs past the season's last gameweek in the data: GW38 for finished
seasons, the latest played gameweek for the live season. Null means "not enough data
yet", never a partial sum.

### Schedule: `schedule.load_played_schedule()` and `schedule.load_live_schedule()`

**One row per player per fixture**, keyed on (`season`, `code`, `fixture_id`), with only
when and against whom: `gameweek`, `kickoff_time`, `opponent_id`, `opponent_name` and
`is_home`. It's what predictors' fixture counts come from, and where opponent features
will come from.

- **Played** (`load_played_schedule`, same arguments as `load_player_gameweeks`): the
  fixtures as they were finally played, taken from the per-fixture table. Backtests use it.
- **Live** (`load_live_schedule`): the fixtures in gameweeks FPL hasn't finished checking,
  as `fetch-data`'s snapshot schedules them, for every player at their *current* team
  (assistant managers left out). A postponed fixture with no gameweek yet is left out.
  Forward predictions use it.

Salah's 2024-25, played, around Liverpool's GW15 blank (the Everton game was postponed):

| season  | gameweek | fixture_id | kickoff_time         | code   | opponent_id | opponent_name | is_home |
|---------|----------|------------|----------------------|--------|-------------|---------------|---------|
| 2024-25 | 13       | 125        | 2024-12-01 16:00 UTC | 118748 | 13          | Man City      | true    |
| 2024-25 | 14       | 139        | 2024-12-04 19:30 UTC | 118748 | 15          | Newcastle     | false   |
| 2024-25 | 16       | 155        | 2024-12-14 15:00 UTC | 118748 | 9           | Fulham        | true    |
| 2024-25 | 17       | 169        | 2024-12-22 16:30 UTC | 118748 | 18          | Spurs         | false   |

**Fixture counts:** `schedule.count_upcoming_fixtures(schedule, players)` gives
`fixtures_next_n` for each (`season`, `gameweek` t, `code`): the player's fixtures in
gameweeks t to t + n − 1. A blank counts 0 and a double 2. So Salah's GW14 counts are 1, 2
and 4. A count is null when its window runs past the season's last scheduled gameweek,
like the targets.

### Players: `players.load_player_seasons()`

**One row per player per season**, keyed on (`season`, `code`), with `element`,
`first_name`, `second_name`, `web_name` and `position`. Every player FPL listed that season
is in it, including those who never played; assistant managers are left out. Names are kept
exactly as FPL gives them, accents and all. `web_name` sometimes drops the accents, so match
on the full names. It's where Understat matching gets its names.

`live.load_combined_player_seasons()` takes the same arguments as `load_player_gameweeks`,
with the live season from the bootstrap. Names aren't part of `check-drift`: FPL sometimes
corrects a spelling, and that isn't drift in the data we model on.

| season  | code   | element | first_name | second_name          | web_name | position |
|---------|--------|---------|------------|----------------------|----------|----------|
| 2024-25 | 226597 | 3       | Gabriel    | dos Santos Magalhães | Gabriel  | DEF      |
| 2024-25 | 184029 | 13      | Martin     | Ødegaard             | Ødegaard | MID      |
| 2024-25 | 476344 | 38      | Jhon       | Durán                | Duran    | FWD      |
| 2024-25 | 118748 | 328     | Mohamed    | Salah                | M.Salah  | MID      |

### Understat: `understat.load_understat_player_matches()`

**One row per Understat player per Premier League match**, keyed on (`understat_id`,
`match_id`), for 2016-17 to 2024-25, as saved by `build-understat`.
Columns: `season`, `date`, `match_id`, `understat_id`, `player_name`, `home_team`,
`away_team` (FPL's names), `home_goals`, `away_goals`, `minutes`, `position`, `goals`,
`xg`, `npg`, `npxg`, `xa`, `assists`, `shots`, `key_passes`, `xg_chain`, `xg_buildup` and
`source` (`"vaastav"` or `"kaggle"`). It isn't joined to FPL's tables yet: matching
Understat players to FPL's `code` is its own ticket, and gives each player's team and side.

- **vaastav's row is kept where both copies have a player's match; Kaggle fills the rest.**
  The build refuses to run if they disagree on any shared player-match: counts exactly,
  expected stats within 0.0001. On the real files they agree on all 73,458 (xG within 0.00001).
- **Kaggle has no `npg` or `npxg`,** so they're rebuilt from its shots: goals and xG less the
  player's penalty goals and penalty xG in that match. The rebuilt values are part of the
  agreement check, and match vaastav's on every shared row.

- **vaastav's files have every league**, with no league column; Kaggle's are filtered to `EPL`. A match is kept when both teams
  were in FPL that season, after mapping Understat's names to FPL's (`UNDERSTAT_TEAM_NAMES`).
  If exactly one is, the other must be a Premier League team missing from the map, so it raises.
- **A career appears in each folder the player has a file in;** the latest folder wins.
  The folders differ only by rounding (xG by at most 0.000005), and on one date (Fulham v
  Burnley, 2018).
- **Names** come from vaastav's file name or Kaggle's line-up, with Understat's `&#039;`
  turned back into an apostrophe.

| season  | date       | match_id | understat_id | player_name   | home_team | away_team   | minutes | goals | xg   | xa   |
|---------|------------|----------|--------------|---------------|-----------|-------------|---------|-------|------|------|
| 2023-24 | 2023-08-13 | 22283    | 1250         | Mohamed Salah | Chelsea   | Liverpool   | 84      | 0     | 0.21 | 0.39 |
| 2023-24 | 2023-08-19 | 22288    | 1250         | Mohamed Salah | Liverpool | Bournemouth | 90      | 1     | 1.90 | 0.05 |

**Coverage**, as Understat's appearances (minutes > 0) against FPL's:

| Season  | Matches | Appearances | From Kaggle |
|---------|---------|-------------|-------------|
| 2016-17 | 380     | 100%        | 5,695       |
| 2017-18 | 380     | 100% (less 1) | 4,208     |
| 2018-19 | 380     | 100%        | 2,887       |
| 2019-20 | 380     | 100%        | 1,181       |
| 2020-21 to 2023-24 | 380 | 100% | 0          |
| 2024-25 | 309 (to GW31) | 79%   | 0           |

The one missing appearance is Vokes's 1-minute substitute appearance for Burnley at West Ham in
2017-18, which Understat itself doesn't list. 2024-25 after GW31, and 2025-26, aren't in either copy.

## Season quirks

- **Player identity:** `code` is the same player in every season. `element` is a
  per-season id; don't join seasons on it.
- **2016-17 to 2018-19:** `merged_gw.csv` is latin-1, not UTF-8. These seasons have no
  `teams.csv`, so team names come from vaastav's `master_team_list.csv`.
- **2019-20:** FPL numbered the post-lockdown gameweeks 39–47. They're renumbered 30–38,
  and `interrupted_season` is true for the whole season. The 59 rows for fixtures
  postponed from GW29 at lockdown, which were never played in GW29, are dropped.
- **2022-23:** GW7 was called off, so it's a blank for every player. FPL began publishing
  Opta's expected stats and `starts` at GW16, after the World Cup break; vaastav's file
  has 0 for them before that. So `opta_xg`, `opta_xa`, `opta_xgi`, `opta_xgc` and `starts`
  are null for GW1–15, and a blank before GW16 stays null instead of becoming 0. From
  2023-24 they're complete; before 2022-23 they're null throughout.
- **2024-25:** assistant managers (element_type 5, from that season's chip) are dropped.
- **Dropped columns:** vaastav's `xP` is left out on purpose. It was recorded after each
  gameweek, so it would leak the result into training data.
- **Positions** are GK/DEF/MID/FWD, but the live dashboard uses FPL's full names
  ("Goalkeeper"), so match on one or the other deliberately.
- **The schedule is as played.** Each gameweek's fixtures are the ones finally played
  there. At the time, a rearranged fixture or a double may not yet have been known, so
  anything that looks ahead at future fixtures sees a slightly tidier schedule than a
  manager did at the deadline.
- **Players' fixtures follow the club they actually played for.** In the played schedule,
  a backtest at GW18 already follows a January transfer, which a manager couldn't have
  known. Like the point above, it's about where a player played, never what they did there.
  The live schedule uses each player's current team. Rows affected by a transfer may need
  leaving out of test-set evaluation later.
