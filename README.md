# LOOPR

**Teams change. Skill carries over.**

Rank individual players from team wins and losses in Python. Give LOOPR the
lineups and results. It follows players across teams and tournaments without
needing individual stats like goals, assists or eliminations.

[![CI](https://github.com/cesaregarza/loopr/actions/workflows/ci.yml/badge.svg)](https://github.com/cesaregarza/loopr/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/loopr-ranking.svg)](https://pypi.org/project/loopr-ranking/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)
[![Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)

[Quick start](#quick-start) · [Rank your league](#rank-your-league) · [When to use it](#when-to-use-loopr) · [Evidence](#how-well-does-it-work) · [Docs](docs/README.md)

## Quick start

Try the four-tournament demo with Python 3.10+ in a fresh virtual environment.
These examples use the [**0.1.0 development version**](docs/getting-started.md#install-from-a-checkout). From this checkout, run

```bash
python -m pip install .
loopr demo
```

The first four of 20 players in the [simulated 4v4 league](examples/quickstart/)
look like this, with scores rounded for display.

| Rank | Player | Score | Matches |
| ---: | --- | ---: | ---: |
| 1 | Jett | 0.730 | 8 |
| 2 | Mako | 0.722 | 12 |
| 3 | Echo | 0.630 | 13 |
| 4 | Cora | 0.613 | 9 |

Already using `pip install loopr-ranking`? [The PyPI 0.0.1 walkthrough](docs/getting-started.md#using-pypi-001)
uses the older table API. It predates `loopr demo` and `rank_players`.

## Rank your league

For pickup games, list the **winners first** and the losers second. Here
Alice wins with three different teammates. The others finish tied.

```pycon
>>> from loopr import rank_players
>>> board = rank_players([
...     (["Alice", "Bob"],     ["Charlie", "Dave"]),
...     (["Alice", "Charlie"], ["Bob", "Dave"]),
...     (["Alice", "Dave"],    ["Bob", "Charlie"]),
... ])
>>> board.select("player_rank", "player").rows()
[(1, 'Alice'), (2, 'Bob'), (2, 'Charlie'), (2, 'Dave')]

```

Prefer a spreadsheet? Save the following as [matches.csv](examples/pickup/matches.csv).
Use the same name or ID for each person all season.

```csv
date,winners,losers
2025-06-01,Alice|Bob,Charlie|Dave
2025-06-01,Alice|Charlie,Bob|Dave
2025-06-01,Alice|Dave,Bob|Charlie
```

```bash
loopr check matches.csv
loopr rank matches.csv --output rankings.csv
```

`loopr check` reports how many players are connected, how many lineups
played and which teammates the results cannot distinguish. Add
[`--show-groups`](docs/when-to-use-loopr.md#find-inseparable-teammates)
to list those players. Try removing the last two games above. All four
players remain connected, but the results can only separate the two teams.

The short format treats all games as one competition. For separate tournament
weights or a rotating bench, [use event rosters and appearances](docs/getting-started.md#rank-a-tournament).
[Build a historical leaderboard](docs/recipes.md#rebuild-a-past-leaderboard)
or [explain a player's rank](docs/recipes.md#explain-a-players-rank).

## When to use LOOPR

A weekly draft league has 20 individual invitations to the finals. Players
return under stable IDs, change teammates and meet opponents from other
groups. Those crossovers help LOOPR distinguish players. If two players
always compete together, even hundreds of results cannot tell them apart.

```text
Demo, match 3        Comets [Ada + Fern + two teammates]    won together
                               │      ╰───────────╮
Demo, match 8        Comets [Ada + 3]  lost to  Foxes [Fern + 3]
```

**Budget for a full rebuild.** Each update fits the entire supplied history
from scratch. That can cost much more than updating the participants in one
match. For tournaments or weekly pickups, rebuild after each event and serve
the saved leaderboard between events.

The upside is that later results can change how an earlier loss counts.
If a newcomer beats Ada and goes on to beat strong opponents, Ada's score can
recover even if she never plays again. It can also fall. LOOPR neither detects
smurfs nor guarantees a points refund. [See both outcomes in six games](docs/recipes.md#why-an-idle-players-score-can-change).

| What you need | Where to start |
| --- | --- |
| Individual standings across changing lineups, updated after events | **LOOPR** with the default PageRank method |
| Live team matchmaking with a per-player uncertainty estimate | **OpenSkill** |
| A simple running rating for head-to-head players or intact teams | **Elo** |

In [665 Splatoon tournaments](docs/case-studies/splatoon-lineups.md),
all 5,518 players were connected. Among players recorded in one tournament,
**56.4%** had exactly the same match and side history as a teammate.
Among players in two or more, **8.5%** did. Most matches used registered
rosters, so substitutions may be missing. [Check your schedule](docs/when-to-use-loopr.md) with
`loopr check --by-activity` before choosing an invitation cutoff.
Disconnected pools need separate standings. To share counts without
player IDs, [export an aggregate report](docs/reference.md#export-an-aggregate-report).

## How well does it work?

Two communities offer independent comparisons with voters. Neither rating
system used the votes to fit player scores.

| Sample | How often did the ranking agree with voters? | LOOPR | OpenSkill |
| --- | --- | ---: | ---: |
| [Splatoon 4v4](docs/when-to-use-loopr.md#what-peer-votes-tell-us) | Sendou Plus AUC within each tier, averaged equally across tiers | **77.7%** | 59.1% |
| [Same vote, harder comparison](docs/when-to-use-loopr.md#what-peer-votes-tell-us) | AUC across 3,500 pairs matched by tier **and** nomination status | **61.5%** | 49.3% |
| [Rocket League 3v3](docs/case-studies/rocket-league.md) | Fan ordering of 334 pairs within eight regional top tens | **73.2%** | 68.4% |

In the November 2025 Splatoon vote, AUC measures how often an accepted
candidate outranked a rejected one, giving half credit for ties. Both rows
use the same 310 active player–tier entries. Matching on nomination status
removes comparisons such as an incumbent versus a new nominee. Players recur
across pairs. OpenSkill uses its conservative score and led in three of the
eight Rocket League regions.

These are measures of agreement with voters. For **match prediction**, test
on later games in your own league. In [141 IPL cricket matches](docs/lineup-ranking.md#real-team-outcomes)
both LOOPR forecasts scored close to giving each side a 50% chance.

## Go further

- [Getting started](docs/getting-started.md) and [Python and CLI reference](docs/reference.md)
- [How LOOPR works](docs/how-loopr-works.md) and [what separates former teammates](docs/when-to-use-loopr.md#what-happened-when-former-teammates-met)
- [Contributing and building the docs](docs/development.md) and [0.1.0 changes](docs/changes.md)

[Apache 2.0](LICENSE)
