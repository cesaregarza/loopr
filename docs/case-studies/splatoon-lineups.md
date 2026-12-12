# Can a connected league distinguish individual players?

All **5,518 players** in a Splatoon tournament sample belonged to one
connected group. Yet for **1,298 players (23.5%)**, the records showed
at least one teammate who shared every appearance. Whenever either played,
both were on the same side. Team results alone give no way to divide
credit between them.

## How much evidence separates teammates?

| Tournaments played | Players | No matches apart | Only 1–2 matches apart |
| --- | ---: | ---: | ---: |
| One | 1,729 | 976 (56.4%) | 59 (3.4%) |
| Two or more | 3,789 | 322 (8.5%) | 141 (3.7%) |
| **All** | **5,518** | **1,298 (23.5%)** | **200 (3.6%)** |

For each player, compare their record with every teammate they ever had.
Count a match once if they faced each other or if just one played. Use
the **smallest** count across those teammates. A player with zero matches
apart from one teammate and two apart from another appears only in the
zero column. Each percentage uses all players in that row. Players without
a recorded teammate contribute to neither column.

A smaller share of returning players had identical histories. A second tournament
doesn't guarantee that two teammates will play apart, and even one roster
change can move a pair out of the zero column. These counts describe what
the schedule can distinguish. They don't measure ranking accuracy or set
a minimum number of events for eligibility.

## What the records can tell us

We analyzed 28,647 decided matches in 665 tournaments from May 13, 2024
through January 28, 2026. Tournament counts use distinct events in which
the player had a recorded appearance. The check runs before time decay or
tournament weighting and uses neither votes nor player scores.

Only **2,762 matches (9.6%)** had individual appearances recorded for
both sides. The other 25,885 used registered rosters. A substitute might
have played while a registered player sat out, making the recorded
histories look more alike than the actual lineups.

The [SendouQ evaluation notes](https://github.com/cesaregarza/sendouq_analysis/blob/f0656220fcd8c3db61c9f7cad408b0d5a1be92a3/analysis/part1/output/evaluation_manifest.json)
describe the sample and roster coverage. This case study reports only
aggregates. The Splatoon dataset and individual histories are omitted.

## Run the same check on your league

Try this from the repository with the **simulated** four-tournament league.
The cutoff stops after the eighth match, just as players start returning.

```bash
loopr check --by-activity \
  --matches examples/quickstart/matches.csv \
  --participants examples/quickstart/participants.csv \
  --appearances examples/quickstart/appearances.csv \
  --as-of 1701144801
```

At that point, 12 players had entered one event and eight had entered two.
All eight returning players had played apart from every teammate at least
once, but each still had a teammate with only one or two matches apart.
Remove `--as-of 1701144801` to check the complete season.

For your own league, use [event tables](../getting-started.md#rank-a-tournament).
Check appearance coverage first. Before breaking a tie for an invitation,
[inspect the specific pair](../recipes.md#explain-a-players-rank) and
[check how often the cutoff changes](../ranking-support.md). If you share
results, [export an aggregate summary](../reference.md#export-an-aggregate-report)
and review small groups for identifying details.
