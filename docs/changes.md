# Changes in 0.1.0

**In development.** These notes describe the checkout since the 0.0.1 package.

## Upgrading an existing leaderboard

PageRank remains the default. Equal scores now share their rank, so a top-10
selection can include more than ten players. Decide how to handle a tied
invitation cutoff before publishing. For sequential numbering, use
`tie_method="ordinal"` in Python or `--ties ordinal` in the CLI. Rows with
identical scores are ordered by ID. The tie policy changes rank numbers only.

`now_ts` still controls decay without filtering matches. An explicit zero
now means the Unix epoch. To fit only on earlier results, use
[`as_of`](reference.md#dates-and-cutoffs).

A fully connected schedule can now produce `usable_with_caution` if any
teammates share every appearance. `loopr check` still exits with code 0 for
this warning. [List the affected players](when-to-use-loopr.md#find-inseparable-teammates)
with `--show-groups` or read `report.inseparable_groups` in Python.

## What's available

- [Try a league](getting-started.md) with `loopr demo`, then use `rank_players`
  or one CSV. The existing event tables and `loopr rank --matches ...` remain supported.
- [Check a schedule](when-to-use-loopr.md) with `loopr check` or
  `assess_dataset_fit`. Inspect [individual records and comparisons](recipes.md#explain-a-players-rank).
- Try [whole-lineup ratings](lineup-ranking.md) or use the
  [Bradley–Terry helper](bt-matchup-forecasts.md) to evaluate forecasts.
- [Match diagnostics](analysis-and-diagnostics.md) support event-local match IDs.
  A full leaderboard update still recomputes the fit from the supplied history.
