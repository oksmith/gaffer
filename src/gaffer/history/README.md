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

### Understat, from two archives

At time of writing (December 2026), Understat itself is offline. So for training models we fetch the Understat data from two copies
saved before then. Both hold Understat's own match line-ups and shots, and both are
downloaded by hand into the gitignored `data/historical/understat/`:

- **2016-17:** Kaggle's
  [codytipton/player-stats-per-game-understat](https://www.kaggle.com/datasets/codytipton/player-stats-per-game-understat)
  (MIT licence, 289 MB, needs an account), into `kaggle/codytipton-player-stats-per-game/`.
  The build reads `general_game_stats.csv`, `lineup_stats.csv` and `game_events.csv`.
- **2017-18 to 2025-26:** [xGTables](https://www.xgtables.io/understat-data), into
  `xgtables/epl/{start year}/`. The build reads `fixtures.csv`, `appearances.csv` and
  `shots.csv`. It states no licence and asks for credit to Understat, so don't republish
  the files. It has nothing for 2016-17.

To download the xGTables files, run this from the repo root:

```bash
for y in 2017 2018 2019 2020 2021 2022 2023 2024 2025; do for f in appearances fixtures shots; do
  curl -fL --create-dirs -o data/historical/understat/xgtables/epl/$y/$f.csv \
    https://www.xgtables.io/history/epl/$y/$f.csv
done; done
```

Neither copy changes, so they're combined once:

```bash
uv run build-understat
```

This writes `data/historical/understat/player_matches.parquet`, which
`load_understat_player_matches()` reads. The file's Parquet metadata records `kaggle_url`,
`xgtables_url` and `built_at`. Rebuilding overwrites it, so rebuild after changing
`understat.py` or `understat_matching.py`. It needs `fetch-history`'s files too, to match
Understat's players to FPL's.

### Checking Understat against vaastav's copy

```bash
uv run python -m gaffer.history.understat_check
```

vaastav's repository has a third copy, used only for this check. It counts, per season, the
player-matches that differ from the built table or are missing from it, and fails if there
are any. It reads `data/{season}/understat/` for 2021-22 to 2024-25 at `VAASTAV_COMMIT`,
copied to `data/historical/understat/vaastav/{season}/`.

Matches where vaastav has shots but no xG aren't compared. There are two, both in 2024-25: Man
City v Liverpool and Bournemouth v Brentford. vaastav copied them before Understat had worked
out their xG.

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
- **`understat_xg` and `understat_xa`** are joined on from the Understat table, so it needs
  `build-understat` to have been run. They're 0 where a player has no Understat row (they didn't
  play, or it's a blank), and null in a season Understat doesn't cover, such as 2026-27.
  Understat's other stats aren't joined, as FPL has no live version of them. `opta_xg` and
  `opta_xa` are a different model's figures: don't mix the two in one feature.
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
when and against whom: `gameweek`, `kickoff_time`, `opponent_id`, `opponent_name`,
`is_home` and `difficulty`. It's what predictors' upcoming fixtures come from.

`difficulty` is FPL's rating of the fixture for the player's side, from 1 (easiest) to 5. It
starts in 2018-19, so it's null before that. Past seasons' ratings come from vaastav's
`fixtures.csv`, and the live season's from the snapshot.

- **Played** (`load_played_schedule`, same arguments as `load_player_gameweeks`): the
  fixtures as they were finally played, taken from the per-fixture table. Backtests use it.
- **Live** (`load_live_schedule`): the fixtures in gameweeks FPL hasn't finished checking,
  as `fetch-data`'s snapshot schedules them, for every player at their *current* team
  (assistant managers left out). A postponed fixture with no gameweek yet is left out.
  Forward predictions use it.

Salah's 2024-25, played, around Liverpool's GW15 blank (the Everton game was postponed):

| season  | gameweek | fixture_id | kickoff_time         | code   | opponent_id | opponent_name | is_home | difficulty |
|---------|----------|------------|----------------------|--------|-------------|---------------|---------|------------|
| 2024-25 | 13       | 125        | 2024-12-01 16:00 UTC | 118748 | 13          | Man City      | true    | 4          |
| 2024-25 | 14       | 139        | 2024-12-04 19:30 UTC | 118748 | 15          | Newcastle     | false   | 4          |
| 2024-25 | 16       | 155        | 2024-12-14 15:00 UTC | 118748 | 9           | Fulham        | true    | 3          |
| 2024-25 | 17       | 169        | 2024-12-22 16:30 UTC | 118748 | 18          | Spurs         | false   | 3          |

**Upcoming fixtures:** `schedule.summarise_upcoming_fixtures(schedule, players)` describes
each player's fixtures in gameweeks t to t + n − 1, for each (`season`, `gameweek` t, `code`):

- `fixtures_next_n` counts them. A blank counts 0 and a double 2, so Salah's GW14 counts are
  1, 2 and 4.
- `difficulty_next_n` is their average difficulty, with both games of a double counted. It's
  null when the window has no rated fixture, such as a blank in `difficulty_next_1`. Salah's
  GW14 averages are 4.0, 3.5 and 2.75.

Both are null when the window runs past the season's last scheduled gameweek, like the
targets.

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
`match_id`), for 2016-17 to 2025-26, as saved by `build-understat`.
Columns: `season`, `date`, `match_id`, `understat_id`, `player_name`, `home_team`,
`away_team` (FPL's names), `home_goals`, `away_goals`, `minutes`, `position`, `goals`,
`xg`, `npg`, `npxg`, `xa`, `assists`, `shots`, `key_passes`, `xg_chain`, `xg_buildup`,
`source` (`"kaggle"` or `"xgtables"`), and FPL's `fixture_id` and `code`. Join it to the
per-fixture table on (`season`, `fixture_id`, `code`), which also gives each player's team and
side. Use that table's `kickoff_time` rather than `date`, which is a day late for a few evening
matches.

- **`npg` and `npxg` are worked out from the shots,** as neither archive has them per match:
  goals and xG less the player's penalty goals and penalty xG in that match.
- **The build fails rather than save bad data:** if a season has no matches, or a match has
  no players, a repeated player, an unknown team, or shots but no xG.
- **Other leagues are left out,** including a player's matches before they joined the
  Premier League.

**How players are matched** (`understat_matching.py`): a match is FPL's fixture between the same
teams that season. A player is the FPL player who played in every one of their matches and
shares a word of their name, ignoring accents. If several fit, the one with exactly the same
name words is taken.

If any player can't be matched, fits several, or ends up sharing a `code`, the build fails,
saves nothing, and lists them all. Resolve each by adding `understat_id: code` to
`CODE_OVERRIDES`. It has one entry, Evan Ferguson, because of the 2024-25 difference below. All
1,909 players are matched.

| season  | date       | match_id | understat_id | player_name   | home_team | away_team   | minutes | goals | xg   | xa   |
|---------|------------|----------|--------------|---------------|-----------|-------------|---------|-------|------|------|
| 2023-24 | 2023-08-13 | 22283    | 1250         | Mohamed Salah | Chelsea   | Liverpool   | 84      | 0     | 0.21 | 0.39 |
| 2023-24 | 2023-08-19 | 22288    | 1250         | Mohamed Salah | Liverpool | Bournemouth | 90      | 1     | 1.90 | 0.05 |

**Coverage.** Every season has all 380 matches. Understat's appearances (minutes > 0) match
FPL's except for:

- **2017-18:** Understat leaves out Vokes's 1-minute substitute appearance for Burnley at West Ham.
- **2018-19:** appearances match, but Understat credits two goals that FPL doesn't, at
  Huddersfield v Arsenal and Burnley v Fulham.
- **2024-25:** Understat gives Evan Ferguson 13 minutes for Brighton at Nott'm Forest, and FPL
  gives him none.
- **2025-26:** Understat leaves out two 1-minute Bournemouth substitutes against Nott'm Forest
  (Cook and Ünal). It also calls one Arsenal goal at Leeds an own goal, which FPL gives to
  Madueke.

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
- **Difficulty ratings are each season's final ones.** vaastav saved one copy of each
  season's ratings. If FPL changed a rating during the season, a backtest sees the later
  value before the change was made. How often that happened is unknown.
- **Players' fixtures follow the club they actually played for.** In the played schedule,
  a backtest at GW18 already follows a January transfer, which a manager couldn't have
  known. Like the point above, it's about where a player played, never what they did there.
  The live schedule uses each player's current team. Rows affected by a transfer may need
  leaving out of test-set evaluation later.
