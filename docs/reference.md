# Python and command-line reference

Install the [development version](getting-started.md) for the interfaces here.
The distribution is `loopr-ranking`. Import `loopr` in Python.

## Python

| Entry point | Use it for | Result |
| --- | --- | --- |
| `rank_players(games, ...)` | One competition with the actual players on each side | Polars DataFrame with `player_rank`, `player`, `score` and `matches` |
| `rank_entities(matches, participants, appearances=..., ...)` | [Event tables](input-patterns.md) with stable integer IDs | Polars DataFrame keyed by `entity_id` with rank, score, exposure and, for PageRank, `win_pr` and `loss_pr` |
| `assess_dataset_fit(matches, participants, appearances, as_of=...)` | Audit the supplied schedule | Report with `overall_status`, `metrics` and `to_dataframe()` |
| `prepare_rank_inputs(matches, participants, appearances, as_of=...)` | Normalize tables for lower-level code | Prepared matches, participants and optional appearances |

Import these functions from `loopr`. Pass each game as `(winners, losers)` or
`(winners, losers, date)`. Both sides must be nonempty sequences. Use strings
throughout, or integers throughout. Each player can appear only once in a
game. Omit draws and unplayed games. Give everyone a unique, stable key.
The shortcut groups identical lineups in one event. It doesn't infer distinct
tournaments from dates.

### Individual ranking suitability

Both `loopr check` and `assess_dataset_fit` inspect resolved competitive
matches across all pools after any cutoff. Players with no resolved games
are outside this summary. The check runs without fitting scores.

| Report field | Python | Meaning |
| --- | --- | --- |
| Players and matches | `report.metrics["player_count"]` and `report.metrics["resolved_match_count"]` | Distinct players and matches with both sides resolved |
| Connected players | `report.metrics["entity_graph_largest_component_size"]` and `report.metrics["entity_graph_largest_component_fraction"]` | Players in the component with the most comparison share and their fraction of all players |
| Unique lineups | `report.metrics["unique_lineup_count"]` | Distinct sets of teammates on one side, ignoring order, outcome, team names and repeats |
| Median teammates | `report.metrics["median_teammates"]` | Median number of different teammates per player, excluding themselves |
| Inseparable players | `report.metrics["inseparable_player_count"]` | Players who always shared a side with at least one other player whenever either played |
| Inseparable groups | `report.inseparable_groups` | Sorted groups of player IDs with identical match and side histories |
| Excluded players | `report.metrics["excluded_player_count"]` | Players outside the main component in this check |

The check uses equal match weights. Decay and event weights can change
which component a fitted leaderboard retains. Excluded and inseparable
counts can overlap. A player outside the main component may also have
played every match alongside the same teammate.

One inseparable group triggers `usable_with_caution` unless a failing
check already warrants `poor_fit`. Use `loopr check --show-groups` to list
names from a single CSV or IDs from event tables. These groups describe
the recorded lineups. Equal scores alone never trigger this warning.
[Try a two-game example](when-to-use-loopr.md#find-inseparable-teammates)

### Separation by activity

Add `--by-activity` to `loopr check` or pass `by_activity=True` to
`assess_dataset_fit`. The optional `report.activity` DataFrame contains
`events` (`1`, `2+`, `All`), `players`, `inseparable` and `one_or_two_apart`.
It is `None` if the option is off or no competitive match resolves.

For each player, count the matches they played apart from each teammate.
An opposing matchup counts once, as does a match where only one played.
The fewest such matches determines the player's column. Players with
no teammates count only in the total. Counts use the entire history
through the selected cutoff, excluding matches at the cutoff itself.
The breakdown leaves scores, overall status and exit codes unchanged.

Use event tables for comparisons across tournaments. A single CSV of
winners and losers counts as one event even if games span multiple dates.
[Aggregate results and a simulated example](case-studies/splatoon-lineups.md)

### Export an aggregate report

```bash
loopr check examples/pickup/matches.csv --by-activity --summary-json > summary.json
```

The JSON contains the overall status, check statuses, aggregate metrics
and optional activity counts. Python callers can use `report.to_summary_dict()`.
The export omits player names, IDs, group members and diagnostic sample
rows. Use `--show-groups` separately for local investigation. Review small
groups before sharing counts that might identify someone.

The check keeps its usual exit codes. A `poor_fit` still produces a JSON
summary and exits with code 1. Input errors go to standard error.

### Ranking options

- `method="pagerank"` uses [win and loss graphs](how-loopr-works.md). Try
  `method="lineup"` for [recurring squads](lineup-ranking.md). Both return
  individual scores. Higher is better. A score is relative to the fitted
  field and cannot be read as a win probability.
- `tie_method="min"` assigns equal scores the same position, e.g. 1, 1, 3.
  Only exact scores tie. Display rounding can hide real differences.
  `tie_method="ordinal"` gives every row a sequential number.
- `component_policy="keep_largest"` keeps the largest connected group and
  warns if it drops other groups. `"error"` stops on disconnected input.
  `"allow"` keeps all groups. The schedule provides no basis for ordering
  players in separate components.
- `config` accepts an [ExposureLogOddsConfig](engines-and-configuration.md).
  On the event API, `include_teammate_score=True` adds a separate
  `teammate_log_score` for PageRank and leaves `player_rank` unchanged.

### Dates and cutoffs

| Option | Results used | Clock for decay |
| --- | --- | --- |
| `as_of` | Strictly before this UTC date or Unix timestamp | The cutoff |
| `now_ts` | All supplied games | The supplied Unix seconds |
| Neither | All supplied games | Last dated game for `rank_players`, current time for event tables |

Use `YYYY-MM-DD` for midnight UTC or a finite number of seconds since the
Unix epoch. The shortcut requires dates on every game or none. Undated games
have equal recency. The event tables use Unix seconds in `completed_at`,
falling back to `created_at`. A creation date is only a proxy for when a
result became known.

For `as_of`, decided games must be dated. The cutoff is applied before event
weights and connectivity are computed. Only the retained event/team and
event/match keys are kept in the corresponding tables. If `roster_created_at`
is present, rows need a registration time before the cutoff. Otherwise
supply the roster known at that time. Do not pass `now_ts` or a custom
`clock` together with `as_of`. [Historical example](recipes.md#rebuild-a-past-leaderboard)

### Inspect a fitted leaderboard

Construct `engine = LOOPREngine(as_of=...)` or `LOOPREngine(now_ts=...)`.
Call `engine.rank_entities(matches, participants, appearances=...)`.
[Runnable example](recipes.md#explain-a-players-rank)

- `engine.explain_player(id)` returns the ranking row plus matches, wins,
  losses, events and last played time in the resolved history. Use
  `impacts=n` for up to `n` leave-one-match-out rows with PageRank. The
  default `0` skips that calculation.
- `engine.compare_players(a, b)` returns the two rows, `score_gap` (A minus
  B) and `support`. The gap is `None` if the graph separates them or no
  match distinguishes them. [What support measures](lineup-ranking.md#how-much-evidence-separates-two-players)
- [Match-impact diagnostics](analysis-and-diagnostics.md) can reuse work
  within a fit. An updated leaderboard still requires a full refit.

## Command line

```bash
loopr demo --output demo.csv
loopr check examples/pickup/matches.csv
loopr rank examples/pickup/matches.csv --as-of 2025-06-02
loopr rank --matches examples/quickstart/matches.csv \
  --participants examples/quickstart/participants.csv \
  --appearances examples/quickstart/appearances.csv \
  --now-ts 1703520800 --output rankings.parquet
```

The file paths above are relative to the checkout. For `rank` and `check`
choose one of the following input forms.

- A CSV path with exactly `winners,losers` and an optional `date` column.
  Separate players with `|`. The reader trims spaces around keys and
  preserves leading zeroes. Use the table API for names containing `|`.
- `--matches` and `--participants` with optional `--appearances`. Each
  file can be CSV or Parquet.

`check` prints its findings. Exit code 0 covers `good_fit` and
`usable_with_caution`, 1 signals `poor_fit` and 2 signals an input or usage
error. Read warnings before acting on the result.

`rank` and `demo` accept `--method pagerank|lineup`, `--ties min|ordinal`
and `--output`. Without an output path, they write CSV to standard output.
Use `--as-of` on `rank` or `check`. Only `rank` accepts `--now-ts` and
`--component-policy keep_largest|error|allow`. Use `loopr rank --help`
for the full syntax.
