# LOOPR

**Rank individual players from team wins and losses, even when the teams change.**

LOOPR is a Python library and command-line tool for building player leaderboards.
Give it match results and rosters. It follows players across teams and tournaments,
so a new lineup can draw on every member's history. You don't need individual
stats like goals, assists or eliminations.

[Quick start](#quick-start) · [Rank your league](#rank-your-league) · [Evidence](#how-well-does-it-work) · [Documentation](docs/README.md) · [PyPI](https://pypi.org/project/loopr-ranking/)

## When to use LOOPR

Imagine a weekly draft league with 20 individual invitations to the finals.
Everyone plays on a different team each week. Who gets the last spot?

Use LOOPR as a **tournament ranking system** when players return under stable
IDs, teammates sometimes play apart, and opponents connect the groups you
want to compare. That pattern can occur in pickup sports, esports tournaments
and community leagues. Rebuild the leaderboard after each event.

Try swapping two regular teammates' names on every team sheet. If every
lineup stays the same, even hundreds of results give you no evidence to
separate them. Rank intact squads together and keep disconnected pools
separate. [Check your schedule before using a cutoff](docs/when-to-use-loopr.md).

## How well does it work?

We compared rankings built from match results with community votes in two games.
Neither LOOPR nor OpenSkill used votes to fit player ratings.

| Community | What counted as agreement? | LOOPR | OpenSkill |
| --- | --- | ---: | ---: |
| [Rocket League, 3v3](docs/case-studies/rocket-league.md) | Matching the fan order for 334 pairs within eight regional top tens | **73.2%** | 68.4% |
| [Splatoon, 4v4](docs/when-to-use-loopr.md#what-peer-votes-tell-us) | Ranking the accepted candidate higher in 3,500 Sendou Plus pairs matched by tier and nomination status (November 2025) | **61.5%** | 49.3% |

These percentages measure agreement with the voters in each sample. Players
appear in multiple pairs. OpenSkill's conservative rating (mean minus three
standard deviations) led in three of the eight Rocket League regions.

**Do individual ratings still help after teammates split up?** In 850 Splatoon
series where former teammates faced each other, forecasts using each player's
own PageRank rating had lower log loss (0.589) than forecasts that split the
pair's combined strength equally (0.605). [See the five monthly tests](docs/when-to-use-loopr.md#what-happened-when-former-teammates-met).

For match prediction, benchmark on later games from your own league. In
[141 IPL cricket matches](docs/lineup-ranking.md#real-team-outcomes), both
LOOPR forecasts scored close to giving each team a 50% chance.

## Quick Start

Run this in an empty directory with Python 3.10 or later and a fresh virtual
environment. The [sample league](examples/quickstart/) has four tournaments
and 20 players. Each team registers five and fields four.

```bash
python -m pip install loopr-ranking
python -c "from loopr.example_data import write_quickstart_dataset; write_quickstart_dataset('example')"
loopr rank --matches example/matches.csv --participants example/participants.csv \
  --appearances example/appearances.csv --now-ts 1703520800 --output rankings.csv
```

Open `rankings.csv`. You'll find Fern (player 6) in seventh place and Ada
(player 1) in fifteenth. They played together for the Comets, then Fern
joined the Foxes and faced Ada. Here's the same ranking in Python.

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

## Rank your league

Replace the example files with CSV or Parquet tables. A team can change
its name or roster between events. Keep the same integer `entity_id` for
each player across the season.

| File | One row per | Columns |
| --- | --- | --- |
| [matches.csv](examples/quickstart/matches.csv) | Decided match | `event_id`, `match_id`, `winner_id`, `loser_id` |
| [participants.csv](examples/quickstart/participants.csv) | Registered player on a team at an event | `event_id`, `group_id`, `entity_id` |
| [appearances.csv](examples/quickstart/appearances.csv) | Player who actually played in a match | `event_id`, `match_id`, `entity_id`, optional `group_id` |

- **Teams** use `group_id`. The winner and loser IDs refer to those teams
  within the event. If you redraw teams every round, give each new lineup
  its own group ID.
- **Substitutions** are recorded in `appearances`. Omit that file only when
  every registered member played every match for the team.
- **Dates** go in `completed_at` as Unix seconds. The matches table also
  accepts `created_at` as a fallback and `walkover` for unplayed results.
  For a historical ranking, filter out later games first. `now_ts` sets
  the clock for decay and does not filter your data.

For a league without substitutions, these two files are enough.

```python
import polars as pl
from loopr import rank_entities

matches = pl.read_csv("matches.csv")
participants = pl.read_csv("participants.csv")
rankings = rank_entities(matches, participants)
rankings.write_csv("rankings.csv")
```

By default, LOOPR keeps the largest connected group of players and warns if others
drop out. Set `component_policy="error"` to stop on a disconnected schedule.
[Input examples and validation](docs/input-patterns.md) · [Ranking defaults](docs/defaults-and-recipes.md)

## Installation

For the example above, install `loopr-ranking` from PyPI and import `loopr`.
**Use the GitHub checkout for the features below.** The published 0.0.1
release predates the lineup model, schedule checks and Bradley–Terry helper.

```bash
git clone https://github.com/cesaregarza/loopr.git
cd loopr
python -m venv .venv
source .venv/bin/activate  # On Windows PowerShell, use .venv\Scripts\Activate.ps1
python -m pip install .
loopr --version
```

The checkout also supports `python -m loopr.example_data --output-dir example`.

## Choose a ranking method

- **PageRank** is the default. It uses who beat whom, match dates and event
  strength to score each player. You can [measure the impact of removing one match](docs/analysis-and-diagnostics.md)
  or request a separate `teammate_log_score` with `include_teammate_score=True`.
  The extra score leaves `player_rank` unchanged.
- **Whole lineups** use `rank_entities(..., method="lineup")` or
  `loopr rank --method lineup`. Each match compares two lineups, with a
  separate term for recurring squads. Players who always compete together
  receive the same individual score. [Model and simulation results](docs/lineup-ranking.md)

## Check a leaderboard before publishing it

Run this after the Python quickstart to check whether the league is connected
and how many matches distinguish Ada from Fern.

```pycon
>>> from loopr import LOOPREngine, assess_dataset_fit
>>> report = assess_dataset_fit(matches, participants, appearances)
>>> report.metrics["entity_graph_component_count"]
1
>>> engine = LOOPREngine(now_ts=matches["completed_at"].max())
>>> board = engine.rank_entities(matches, participants, appearances=appearances)
>>> engine.lineup_pair_support(1, 6).distinguishing_games
17

```

Try a pair near your invitation cutoff. A match counts when they opposed
each other or only one played. Inspect `report.to_dataframe()` for gaps in
the roster data. To check the whole list, [rebuild the top 20 from different
sets of tournaments](docs/ranking-support.md).

## One-parameter Bradley–Terry forecasts

Use the player log scores from the Python quickstart and two expected rosters
to calculate a pre-match margin. Each unrated roster slot contributes one
unit of strength, the same as a player with a neutral log score. The example
compares two four-player lineups with one new player on each side.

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

## Documentation

- [API and configuration](docs/engines-and-configuration.md) covers `LOOPREngine`
  (an alias for `ExposureLogOddsEngine`), `ExposureLogOddsConfig`, `TickTockEngine`
  and `TTLEngine`.
- [Preparing input tables](docs/input-patterns.md) explains `prepare_rank_inputs(...)`
  and the public column names.
- [How LOOPR works](docs/how-loopr-works.md) walks through a fit.
  [Equations](docs/mathematical-machinery.md) give the mathematical details.
- [Case studies](docs/case-studies/README.md) and the
  [validation guide](docs/validation-harness.md) show how to test your ranking
  system against an independent measure.

## Development

Activate a virtual environment in the checkout to install the test dependencies.

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
```

With `uv`, run `uv sync --extra dev` and `uv run pytest -q`.
LOOPR uses Polars, NumPy and SciPy.

### Docker build

Run the test target or build a wheel and source distribution locally.

```bash
docker build --target test .
docker buildx build --target artifacts --output type=local,dest=dist .
```

## License

[Apache 2.0](LICENSE).
