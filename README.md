# LOOPR

**Ranks individuals from team-level event results.**

`loopr` is a domain-agnostic ranking library for event-based competition data.
It is built for the common real-world case where outcomes are recorded for
groups or teams, but the thing you actually want to rank is individuals. Give
it event results plus who belonged to or appeared for each group, and it
decomposes that team-shaped evidence into entity-level rankings.

The stable public API is:

- `rank_entities(...)` for the one-shot ranking path
- `assess_dataset_fit(...)` for checking whether a dataset matches LOOPR's main input assumptions
- `prepare_rank_inputs(...)` for validating neutral input tables
- `LOOPREngine` when you want engine state, diagnostics, or LOO analysis
- `ExposureLogOddsConfig` when you need to override defaults

`LOOPREngine` is currently an alias for `ExposureLogOddsEngine`.

## When to use LOOPR

Use LOOPR for a post-tournament individual leaderboard when familiar players
compete in changing lineups. A player's history follows their ID across teams.
Matches they play apart help distinguish teammates who previously shared every
win and loss.

If you need a rating update after every match, an online model such as OpenSkill
can update just the players who took part. For a periodic leaderboard, you can
rebuild once after the event and serve the saved rankings between events.
For roster requirements, match forecasts, and a comparison against Splatoon
peer votes, see [Choosing LOOPR for your competition](docs/when-to-use-loopr.md).

## Installation

With Python 3.10 or later, install the current checkout in a virtual environment:

```bash
git clone https://github.com/cesaregarza/loopr.git
cd loopr
python -m venv .venv
source .venv/bin/activate  # On Windows PowerShell, use .venv\Scripts\Activate.ps1
python -m pip install .
loopr --version
```

For the published release, use `python -m pip install loopr-ranking` in a fresh
environment. Both installations use the Python import name `loopr`.

## Quick Start

Group 100 beats group 200 in one match. Each group has one player.
This Python session ranks the winning player (42) ahead of the losing player (7).

```pycon
>>> import polars as pl
>>> from loopr import rank_entities
>>> matches = pl.DataFrame({
...     "event_id": [1], "match_id": [10], "winner_id": [100], "loser_id": [200],
... })
>>> participants = pl.DataFrame({
...     "event_id": [1, 1], "group_id": [200, 100], "entity_id": [7, 42],
... })
>>> rankings = rank_entities(matches, participants, now_ts=1_700_000_000)
>>> rankings["entity_id"].to_list()
[42, 7]

```

For a multi-event example with rotating lineups, run these commands in an empty
directory with the environment still active. The installed package generates the
input CSVs. The timestamp fixes the ranking at the end of the example season.

```bash
python -m loopr.example_data --output-dir example
loopr rank \
  --matches example/matches.csv \
  --participants example/participants.csv \
  --appearances example/appearances.csv \
  --now-ts 1703520800 \
  --output rankings.csv
```

If you installed release 0.0.1 from PyPI, generate the CSVs from Python before
running the same `loopr rank` command:

```python
from loopr.example_data import write_quickstart_dataset

write_quickstart_dataset("example")
```

Open `rankings.csv` to see all 20 players in rank order. You can also invoke
the command as `python -m loopr rank` with the same arguments.

If your spreadsheets look like this, you are on the happy path.

`matches.csv`

| event_id | match_id | winner_id | loser_id | completed_at |
| --- | --- | --- | --- | --- |
| 1 | 10 | 100 | 200 | 1700000000 |
| 1 | 11 | 100 | 300 | 1700003600 |
| 1 | 12 | 300 | 200 | 1700007200 |

`participants.csv`

| event_id | group_id | entity_id |
| --- | --- | --- |
| 1 | 100 | 1 |
| 1 | 100 | 2 |
| 1 | 200 | 3 |
| 1 | 200 | 4 |
| 1 | 300 | 5 |
| 1 | 300 | 6 |

`appearances.csv` (optional)

| event_id | match_id | entity_id | group_id |
| --- | --- | --- | --- |
| 1 | 10 | 1 | 100 |
| 1 | 10 | 2 | 100 |
| 1 | 10 | 3 | 200 |
| 1 | 10 | 4 | 200 |

If you omit `appearances`, `loopr` assumes the full event-level group roster
participated in each result.

The repository also includes the generated league CSVs in
[`examples/quickstart/`](examples/quickstart/).

## Individual scores for recurring lineups

When players often compete with the same teammates, request a second score
that uses their appearances in other lineups to help attribute team results.

```python
rankings = rank_entities(
    matches, participants, appearances=appearances, include_teammate_score=True
)
individual_order = rankings.sort("teammate_log_score", descending=True)
```

The adjustment treats each base log score as an equal mix of the individual
score and the average score of that player's lineups, weighted by the fitted
match weights. Players with identical histories remain tied. The
`player_rank` column and match-impact diagnostics use the original `score`.

## Ranking from whole lineups

Use `rank_entities(matches, participants, appearances=appearances, method="lineup")`
or add `--method lineup` to the `loopr rank` command. Each match contributes one
weighted comparison between the actual lineups. Recurring squads get a separate
coefficient so their shared performance can be distinguished from individual
strength. The output contains `player_rank`, `entity_id`, `score` and `exposure`.

Use `engine.lineup_pair_support(player_a, player_b)` after either ranking method to see how much the recorded lineups distinguish the two players. [Reading an individual comparison](docs/lineup-ranking.md#how-much-evidence-separates-two-players)

The default method is `pagerank`. Its match-impact diagnostics and optional
`teammate_log_score` apply to PageRank scores. Both methods support the existing
appearance overrides, time weighting and connected-component policies. On reserved
simulations the lineup fit recovered individual skill more accurately, while team
forecast accuracy varied with the schedule.
[See the benchmark results and model specification.](docs/lineup-ranking.md)

## One-parameter Bradley–Terry forecasts

Use the player log scores and the two expected rosters to calculate a pre-match
margin. Each unrated roster slot contributes one unit of team strength, the same
as a player with a neutral log score. The quickstart rankings illustrate two cold starts.

```pycon
>>> from loopr import bt_matchup_margin
>>> scores = dict(rankings.select("entity_id", "score").iter_rows())
>>> bt_matchup_margin(scores, [9001], [9002])
0.0
>>> bt_matchup_margin(scores, [42, 9001], [7, 9002]) > 0
True

```

To forecast a win for side A, use `scipy.special.expit(alpha * margin)`. Fit the
single slope `alpha` on an earlier set of games with the same roster convention.
[Forecast experiments and calibration example](docs/bt-matchup-forecasts.md).

## Recommended Defaults

For most users, the right starting point is:

- `rank_entities(...)`
- default configuration
- `appearances` included whenever available

By default, `rank_entities(...)` keeps only the largest connected component of
the resolved comparison graph. If the graph is disconnected, LOOPR warns and
drops the smaller disconnected pieces before ranking. Use
`component_policy="allow"` to keep all components anyway or
`component_policy="error"` to fail fast instead.

Treat the output as a ranking signal, not a calibrated probability-like score.
Tune only after you have an external validation target or a clear operational
reason. The deeper guidance lives in the repository docs under
`docs/defaults-and-recipes.md` and `docs/validation-harness.md`.

## Public Input Shape

The main public path expects binary group-result inputs and returns
individual/entity rankings.

### Matches

Required columns:

- `event_id`
- `match_id`
- `winner_id`
- `loser_id`

Optional columns:

- `completed_at`
- `created_at`
- `walkover`

### Participants

Required columns:

- `event_id`
- `group_id`
- `entity_id`

### Appearances

Optional per-match participation data:

- `event_id`
- `match_id`
- `entity_id`
- optional `group_id`

If `appearances` are present, `loopr` uses them to determine who actually
played in a result instead of assuming the full roster participated.

## Stable API

For published usage, prefer these as the supported surface:

- `assess_dataset_fit(...)`
- `rank_entities(...)`
- `loopr rank`
- `prepare_rank_inputs(...)`
- `LOOPREngine`
- `ExposureLogOddsConfig`

The public API is neutral-schema-only. Inputs using the older
`tournament` / `team` / `user` naming are not part of the supported public
surface.

## Engine Summary

### `LOOPREngine` / `ExposureLogOddsEngine`

The recommended default. It is volume-neutral, exposure-based, supports time
decay and inactivity decay, and includes exact leave-one-match-out analysis.

### `TickTockEngine`

An iterative tournament-influence engine that alternates between entity rating
updates and tournament-strength updates.

### `TTLEngine`

A hybrid flow that uses tick-tock tournament influence updates with a rating
backend such as the log-odds backend.

## Documentation

README is the general entrypoint. The advanced docs live in the repository
under `docs/`, including:

- `docs/README.md`: advanced docs index
- `docs/input-patterns.md`: schema guidance and normalization
- `docs/how-loopr-works.md`: technical walkthrough
- `docs/mathematical-machinery.md`: equations and intuition
- `docs/engines-and-configuration.md`: engine comparison and configuration
- `docs/defaults-and-recipes.md`: starting setup and baseline recipes
- `docs/validation-and-benchmarks.md`: evaluation guidance
- `docs/validation-harness.md`: reusable validation contract
- `docs/ablations.md`: ingredient-level comparison design
- `docs/case-studies/README.md`: applied examples
- `docs/analysis-and-diagnostics.md`: diagnostics and LOO analysis

## Common Next Steps

- Use `assess_dataset_fit(...)` before serious tuning when you want a quick read on appearance coverage, roster fallback risk, and participant/appearance alignment.
  It is a heuristic suitability check for LOOPR's global-ranking assumptions,
  not a guarantee of ranking quality and not merely a schema or runtime-validity check.
  It also reports whether the resolved entity comparison graph is disconnected,
  how much share mass sits outside the largest component, and whether ranking
  the dataset as-is is a bad fit for LOOPR.
- Use `prepare_rank_inputs(...)` when you want schema validation before ranking
  or when debugging normalized inputs.
- Pass `appearances` when match-level participation differs from the stored
  roster.
- Start with `rank_entities(...)` and the default config, then validate before
  tuning; see `docs/defaults-and-recipes.md` in the repository.

## Development

To test a source checkout, activate a virtual environment and run:

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
```

With `uv`, run `uv sync --extra dev` and `uv run pytest -q`.

The codebase uses Polars, NumPy, and SciPy for the main compute path.

### Docker build

The wheel and sdist release path is also available through the multi-stage
`Dockerfile`.

Run tests and quickstart smoke inside Docker:

```bash
docker build --target test .
```

Build distributable artifacts into a local directory:

```bash
docker buildx build --target artifacts --output type=local,dest=dist .
```

## License

Apache-2.0. See [LICENSE](LICENSE).
