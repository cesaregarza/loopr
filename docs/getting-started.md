# Getting started

## Install from a checkout

Use Python 3.10 or later. To get the development version with `demo`,
`check` and `rank_players`, clone the repository and install it locally.

```bash
git clone https://github.com/cesaregarza/loopr.git
cd loopr
python -m venv .venv
source .venv/bin/activate
python -m pip install .
loopr --version
loopr demo
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.
The demo runs locally. It simulates 20 players in four 4v4 tournaments.
Jett leads with a score of about 0.730 in eight matches. Save the full
board with `loopr demo --output rankings.csv`.

## Choose an input format

[One CSV](recipes.md#rank-pickup-games) works when each row names everyone
who played and you want one competition. Use separate tables if you have
event IDs, want event weighting, or need to track substitutes.

## Rank a tournament

From an empty working directory with LOOPR installed, write the sample tables
and run the same commands you would use on your own export.

```bash
python -m loopr.example_data --output-dir example
loopr check --matches example/matches.csv --participants example/participants.csv \
  --appearances example/appearances.csv
loopr rank --matches example/matches.csv --participants example/participants.csv \
  --appearances example/appearances.csv --now-ts 1703520800 --output rankings.csv
```

| File | One row per | Columns |
| --- | --- | --- |
| `matches.csv` | Decided match | `event_id`, `match_id`, `winner_id`, `loser_id`, optional `completed_at` in Unix seconds |
| `participants.csv` | Registered player on a team at an event | `event_id`, `group_id`, `entity_id` |
| `appearances.csv` | Player who took part in a match | `event_id`, `match_id`, `entity_id`, optional `group_id` |

Winner and loser IDs refer to a team (`group_id`) within an event. Give each
person a stable integer `entity_id` across events. A match ID can recur at
another event. Supply one result per `(event_id, match_id)`. For five registered
players with four starters, list the four who played on **each** side of
each match. If everyone always plays, omit the appearances file.
[More input examples](input-patterns.md)

The table output uses IDs. Join `example/entities.csv` for display names.
Ada and Fern won together for the Comets in match 3, then faced each other
in match 8. Fern finishes seventh and Ada fifteenth.

## Using PyPI 0.0.1

For the older published interface, install `python -m pip install loopr-ranking==0.0.1`
in a separate environment. This Python example also works on the development
version. It fixes the decay clock at the last result in the sample.

```pycon
>>> import polars as pl
>>> from loopr import rank_entities
>>> from loopr.example_data import build_quickstart_frames
>>> league = build_quickstart_frames()
>>> matches = league["matches"]
>>> rankings = rank_entities(
...     matches, league["participants"], appearances=league["appearances"],
...     now_ts=matches["completed_at"].max(),
... )
>>> board = rankings.join(league["entities"], on="entity_id").sort("player_rank")
>>> pair = board.filter(pl.col("entity_name").is_in(["Ada", "Fern"]))
>>> pair.select("entity_name", "player_rank").rows()
[('Fern', 7), ('Ada', 15)]

```

To use `as_of`, review a player's matches, or compare teammates, install
the checkout and follow the [recipes](recipes.md).
