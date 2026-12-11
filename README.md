# LOOPR

**Rank individual players from team wins and losses.**

LOOPR is a Python library for competitions where players return and teams
change. Give it match results and the players on each side. It follows each
player across lineups and builds a season leaderboard that you can update
after each tournament. The default PageRank method accounts for who beat
whom, how recently they played and the strength of each event.

## When to use LOOPR

Consider LOOPR for a periodic leaderboard, such as the season standings for
a weekly 4v4 cup. Look for three things in your league.

- **Returning players.** You can identify the same person across events and
  tell who played each match, including substitutes.
- **Changing teammates.** Players sometimes compete apart. Those results help
  distinguish teammates who share many wins and losses.
- **Shared opponents.** Matches link the groups you want to rank together,
  either directly or through other players.

Try swapping two regular teammates' names on every team sheet. If every
lineup stays the same, their results give you equal evidence for both
players, however many matches they played.

We tested this on **850 competitive Splatoon series** where former teammates
faced each other. Both LOOPR methods predicted results better with each
player's own rating than with an equal split of their combined strength.
The improvement in log loss held in all five months tested.
[Check your schedule and see the evidence](docs/when-to-use-loopr.md).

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

In the example league, Ada and Fern play together for the Comets in the first
tournament. In the second, Fern joins the Foxes and faces Ada. Rank all 20
players across four tournaments, then look up the two former teammates.

```pycon
>>> import polars as pl
>>> from loopr import rank_entities
>>> from loopr.example_data import build_quickstart_frames
>>> league = build_quickstart_frames()
>>> matches = league["matches"]
>>> participants = league["participants"]
>>> appearances = league["appearances"]
>>> rankings = rank_entities(
...     matches, participants, appearances=appearances,
...     now_ts=matches["completed_at"].max(),
... )
>>> board = rankings.join(league["entities"], on="entity_id").sort("player_rank")
>>> pair = board.filter(pl.col("entity_name").is_in(["Ada", "Fern"]))
>>> pair.select("entity_name", "player_rank").rows()
[('Fern', 7), ('Ada', 15)]

```

Each team registers five players and fields four. The `appearances` table
records which four played each match. To try the same season from the
command line, run these commands in an empty directory with the environment
still active. The timestamp is the end of the example season.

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

For your own league, use the following columns in each file.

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
as a player with a neutral log score. The example compares two four-player
lineups with one new player on each side.

```pycon
>>> from loopr import bt_matchup_margin
>>> scores = dict(rankings.select("entity_id", "score").iter_rows())
>>> bt_matchup_margin(scores, [9001], [9002])
0.0
>>> bt_matchup_margin(scores, [2, 6, 11, 9001], [1, 7, 15, 9002]) > 0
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

- `rank_entities(...)` ranks players in one call. Use `loopr rank` from the command line.
- `assess_dataset_fit(...)` checks participation data and connectivity.
- `prepare_rank_inputs(...)` validates and normalizes the input tables.
- `LOOPREngine` provides fitted state, diagnostics and leave-one-match-out analysis.
  It is currently an alias for `ExposureLogOddsEngine`.
- `ExposureLogOddsConfig` lets you override the defaults.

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
