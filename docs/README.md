# Rank players across changing teams

LOOPR builds individual leaderboards from team results. Keep the same ID for
each player, record who took part, and rerun the ranking after each event.

## Where should I start?

| I have… | Start here |
| --- | --- |
| Five minutes and no data | [Install LOOPR and run the built-in league](getting-started.md) |
| Names and a winner for each game | [Rank pickup games from one CSV](recipes.md#rank-pickup-games) |
| Tournament exports with rosters and substitutes | [Rank a tournament](getting-started.md#rank-a-tournament) and [check the column names](input-patterns.md) |
| A leaderboard and a cutoff for invitations | [Compare two players](recipes.md#explain-a-players-rank) and [measure stability](ranking-support.md) |
| A question about cost or live updates | [Choose between offline and online ratings](when-to-use-loopr.md#leaderboards-live-ratings-and-forecasts) |

## How much can I trust the ranking?

- [Check whether the schedule separates players](when-to-use-loopr.md).
- [See why a player's score can change between appearances](recipes.md#why-an-idle-players-score-can-change).
- [Compare rankings with community votes](case-studies/README.md) or [known skill in simulations](lineup-ranking.md#reserved-simulations).
- [Evaluate your league](validation-harness.md) and [choose a fair baseline](ablations.md).

## How do I integrate it?

- [Python and CLI reference](reference.md), [configuration](engines-and-configuration.md) and [defaults](defaults-and-recipes.md)
- [Scoring pipeline](how-loopr-works.md), [equations](mathematical-machinery.md) and [match impact](analysis-and-diagnostics.md)
- [Match forecasts](bt-matchup-forecasts.md), [benchmarks](validation-and-benchmarks.md) and [development](development.md)
- [Changes in 0.1.0](changes.md)
