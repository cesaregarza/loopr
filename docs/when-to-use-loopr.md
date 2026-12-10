# When to use LOOPR

LOOPR answers an individual ranking question from team results. For example,
after a season of pickup tournaments, which returning players performed well
across different teams and opponents? Start with the default PageRank method
in `rank_entities(...)` for this kind of leaderboard. It weights results by
recency and tournament strength. If a casual event uses different rules,
decide whether it belongs on the same leaderboard before fitting.

## Can the schedule distinguish the players?

Suppose Ari and Bo enter every tournament together and play every match on the
same side. Their records contain the same wins and losses against the same
opponents. The results give them equal credit even if spectators can tell their
contributions apart. If Ari later plays with a different squad, that squad's
results add evidence about Ari. The comparison becomes more informative as
both players face opponents connected to the rest of the field. The same logic
applies to pickup basketball or any league where players switch sides across
games and the organizer records who played.

- **Track returning players.** Keep the same `entity_id` when a player changes
  teams. A new lineup of known players carries individual match histories into
  the next event. A debutant has no such history yet.
- **Record who played.** Supply per-match `appearances` when teams use
  substitutes. With only an event roster, LOOPR credits every registered
  teammate for the match, including a reserve who sat it out. [Input tables and appearance overrides](input-patterns.md)
- **Check that the pools overlap.** Use `assess_dataset_fit(...).to_dataframe()`
  to inspect appearance coverage and connectivity. The default leaderboard
  keeps the largest connected component. If two leagues have entirely separate
  players and opponents, publish a ranking for each league. To see how far down
  your leaderboard individual ranks stay reproducible, run the
  [ranking support diagnostic](ranking-support.md).

If some lineups recur and their players also compete apart, you can compare
the default ranking with `method="lineup"`. It fits a shared term for a
recurring squad alongside individual player scores. [Whole-lineup ranking](lineup-ranking.md)

## Leaderboards, live ratings, and forecasts

For a tournament leaderboard, rebuild after results are final and serve that
snapshot until the next event. Time a full rebuild on your own match history
to see whether it fits your refresh schedule. For live matchmaking, an online
rating such as OpenSkill can start from saved ratings and update only the
players in the latest match. [Synthetic ranking benchmark](../benchmarks/benchmark_rank_entities.py)

If the goal is to predict the winner, evaluate team forecasts on later matches.
For each historical snapshot, filter the inputs to information available at
the cutoff before fitting. `now_ts` sets the reference time for decay. Use the
expected lineups and `bt_matchup_margin(...)`, fit the single Bradley–Terry
slope on an earlier calibration period, and compare held-out log loss or Brier
score with your baseline. [Forecasting with incomplete lineups](bt-matchup-forecasts.md)

## What peer votes tell us

The November 2025 Sendou Plus peer vote in competitive Splatoon had 310 active
player–tier entries with scores from both methods. Averaging the three tiers
equally, LOOPR placed a passing candidate above a failing one **77.7%** of
the time. OpenSkill's conservative rating (mean minus three standard
deviations) did so **59.1%** of the time. Restricting comparisons to candidates
with the same tier and nomination status gave **61.5%** and **49.3%**,
respectively, with each eligible pair weighted equally. These figures measure agreement with the community's
admission decisions in that round. [Published results for all methods](https://github.com/cesaregarza/sendouq_analysis/blob/f0656220fcd8c3db61c9f7cad408b0d5a1be92a3/analysis/part1/output/tables/plus_methods.csv)

For another competition, choose an individual ranking target that matters
there, freeze both models before the evaluation, and compare them on the
same players. [Validation guide](validation-harness.md)
