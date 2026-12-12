# When to use LOOPR

Your weekly cup crowns a team champion, but your end-of-season event has
20 individual invitations. How do you compare players who entered with a
different squad every week? LOOPR follows their player IDs across lineups
and ranks them using their teams' results.

Start with PageRank. Each update recomputes the entire supplied history.
Rebuild the leaderboard after each event and serve the saved rankings between events.
If a casual cup uses different rules, decide whether its results belong on
the same leaderboard before fitting.

## Can the schedule distinguish the players?

| Check your records | What to do |
| --- | --- |
| Can you follow a player between teams? | Use one `entity_id` per person across events, even when names change. |
| Do the rosters show who played? | Event rosters work when everyone plays every match. For substitutions, supply per-match `appearances` so the reserve sitting out gets no credit for that match. |
| Do regular teammates ever play apart? | Look for matches where just one played or where they faced each other. If squads always stay intact, rank the squads. |
| Do the groups you want to compare overlap? | Look for shared opponents, players who move between groups or crossover events. Publish separate standings for disconnected pools. LOOPR keeps the largest connected component by default. |
| Do the same players return often enough for your decision? | Rebuild the ranking from different sets of tournaments. For a top-20 invitation list, check how often the same 20 players qualify. |

In the [Splatoon case study](case-studies/splatoon-lineups.md), every player
was connected, yet almost one in four had the same match and side history
as a teammate. Use `loopr check --by-activity` to see how often this happens
among players who enter once and those who return.

## Find inseparable teammates

A connected schedule can still give two players exactly the same record.
Save these two games as `matches.csv`.

```csv
date,winners,losers
2025-06-01,Alice|Bob,Charlie|Dave
2025-06-02,Alice|Charlie,Bob|Dave
```

```bash
loopr check matches.csv --as-of 2025-06-02 --show-groups
loopr check matches.csv --show-groups
```

The first command stops before June 2. All four players are connected,
but the only result gives Alice and Bob identical credit. The same goes
for Charlie and Dave. The report begins with `usable_with_caution`.

```text
Individual ranking suitability
  Players                            4
  Matches                            1
  Connected players         4 (100.0%)
  Unique lineups                     2
  Median teammates                   1
  Inseparable players                4
  Inseparable groups                 2
  Excluded players                   0

Inseparable groups
  'Alice', 'Bob'
  'Charlie', 'Dave'
```

The second command includes the rematch. Alice and Bob faced each other,
as did Charlie and Dave. The report now finds four distinct lineups and
zero inseparable players. One game apart resolves the identical histories.
You still need more evidence to make a close selection confidently.

The check uses the players recorded on each side. A missing side falls
back to its registered roster, which can hide substitutions. Check
appearance coverage before interpreting a warning. [Report fields](reference.md#individual-ranking-suitability)

## Try the checks on a small league

The [quickstart](getting-started.md#rank-a-tournament) follows Ada (ID 1) and Fern (ID 6).
They play together in match 3 and on opposite sides in match 8. With the
repository version installed, run this example in Python.

```pycon
>>> from loopr import LOOPREngine, assess_dataset_fit
>>> from loopr.example_data import build_quickstart_frames
>>> league = build_quickstart_frames()
>>> matches = league["matches"]
>>> participants = league["participants"]
>>> appearances = league["appearances"]
>>> report = assess_dataset_fit(matches, participants, appearances)
>>> report.metrics["entity_graph_component_count"]
1
>>> report.metrics["unique_lineup_count"], report.inseparable_groups
(45, ())
>>> first = assess_dataset_fit(matches, participants, appearances, as_of=1700000001)
>>> first.inseparable_groups
((1, 9, 13, 17), (2, 5, 14, 18))
>>> early = assess_dataset_fit(
...     matches, participants, appearances, as_of=1701144801, by_activity=True
... )
>>> early.activity.rows()
[('1', 12, 5, 6), ('2+', 8, 0, 8), ('All', 20, 5, 14)]
>>> engine = LOOPREngine(now_ts=matches["completed_at"].max())
>>> rankings = engine.rank_entities(matches, participants, appearances=appearances)
>>> pair = engine.lineup_pair_support(1, 6)
>>> pair.games_a, pair.games_b, pair.distinguishing_games
(10, 10, 17)

```

The early [activity table](reference.md#separation-by-activity) shows event
count, players, players with zero matches apart, and players with just one
or two apart. By the end of the simulated season all players had played
apart from every teammate.

Ada and Fern played ten matches apiece. Sixteen involved just one of them,
one put them on opposing sides and one put them on the same side. Those
17 matches apart help distinguish them. The shared result counts equally
for both.

To check your own league, replace the three example frames with your
[input tables](input-patterns.md). Inspect `report.to_dataframe()` for
roster gaps and disconnected groups. Then check pairs near your invitation
cutoff. A connected league can still contain inseparable teammates. [Interpreting the pair diagnostic](lineup-ranking.md#how-much-evidence-separates-two-players)

For a league-wide check, run the [ranking support diagnostic](ranking-support.md)
with `--top-k 20` for the invitation example. In a separate January 2026
Splatoon check, two leaderboards built from different halves of the events
shared **67 of the top 100 players** on average. Set your tolerance for
movement before choosing a cutoff. If the last few spots change hands
frequently across splits, consider a qualifying round for those spots.

## What happened when former teammates met?

Suppose two former teammates face each other. Their ratings give them three
units of strength and one unit respectively. Keep the other six players
fixed. Would a forecast work as well if each former teammate got two units?
What if they swapped ratings?

We ran this test on **850 series across 174 Splatoon tournaments** from
April through August 2025. Both ranking methods gave lower log loss with
each player's own rating than with an equal split or a swap in all five
months. Log loss penalizes confident mistakes more heavily. Lower is better.

| Ranking method | Own ratings | Equal shares | Swapped ratings |
| --- | ---: | ---: | ---: |
| PageRank (default) | **0.58885** | 0.60515 | 0.62567 |
| Whole lineup | **0.55735** | 0.58592 | 0.68161 |

Compare the three forecasts within each row. Only the two former teammates'
ratings change. Their individual ratings carried information about later
results even after they joined different teams. These matches use registered
rosters as a proxy for who played, so substitutions can affect the result.

<details markdown="1">
<summary>How to repeat the former-teammate test</summary>

Use `tournaments.parquet`, `players.parquet` and `resolved_matches.parquet`
from the [published SendouQ archive](https://github.com/cesaregarza/sendouq_analysis/tree/f0656220fcd8c3db61c9f7cad408b0d5a1be92a3/analysis/part1/output/intermediate).
This was an exploratory replay. The eligibility rules below define this
sample. Choose criteria for your own league before inspecting its results.

1. Use disjoint 4v4 rosters registered by event start. Keep series with
   `timestamp_source="last_game_finished_at"` and a finish time at or
   after the tournament start. At each UTC month boundary, train on events
   whose last recorded series predates the boundary. Evaluate events that
   start and finish within the month.
2. Fit each method with the [180-day recipe](https://github.com/cesaregarza/loopr/blob/main/benchmarks/ranking_support.py)
   and `component_policy="allow"`. Set `now_ts` to the boundary after
   filtering the input. Fit one [Bradley–Terry slope](bt-matchup-forecasts.md)
   per method on 3,926 January–March 2025 series by minimizing mean log
   loss over slopes from 0.1 to 10. Freeze it for April–August.
3. Count opposing players with at least four earlier events each who teamed
   up in at least two earlier events and on at least two distinct fours.
   Check eligibility using only the history before the monthly cutoff.
4. Convert log scores to strengths with `exp(score)`. Keep the pair's total
   strength fixed when giving them equal shares or swapping them. Score
   each change separately. Average losses within each series, then across
   series, so every series has equal weight.

There were 1,759 pair appearances covering 859 distinct pairs. Over 4,000
paired resamples of whole tournaments, the 95% interval for the reduction
in log loss relative to an equal split was 0.0122 to 0.0203 for PageRank
and 0.0145 to 0.0433 for the lineup method. Players recur across events.

</details>

## What peer votes tell us

A different test asks whether the ranking agrees with community judgments.
In the November 2025 Sendou Plus round, 310 active player–tier entries had
scores from both LOOPR and OpenSkill. For **3,500 pairs in the same tier
with the same nomination status**, LOOPR ranked the passing candidate above
the failing one **61.5%** of the time. OpenSkill's conservative rating
(mean minus three standard deviations) did so **49.3%** of the time.

Comparing within tier regardless of nomination status and weighting the
three tiers equally gave 77.7% and 59.1%, respectively. These results
describe that round's admission decisions. The lower half of the leaderboard
had too few candidates for a comparable check.
[Published comparison](https://github.com/cesaregarza/sendouq_analysis/blob/f0656220fcd8c3db61c9f7cad408b0d5a1be92a3/analysis/part1/output/tables/plus_methods.csv)
· [Coverage by rank and activity](ranking-support.md)

## Leaderboards, live ratings, and forecasts

A rebuild can be much more expensive than a single incremental update.
It also lets later wins change the strength attributed to earlier opponents.
[Try a six-game example](recipes.md#why-an-idle-players-score-can-change)
where an idle player's score moves in either direction. The fast routines
for measuring one match's impact apply to an existing fit. They do not
turn the leaderboard into an online rating system.

- **Season standings.** Start with PageRank. If squads recur and their
  members also play apart, compare `method="lineup"`. It fits a separate
  effect for each recurring lineup. [Whole-lineup ranking](lineup-ranking.md)
- **Live matchmaking.** Time a full rebuild on your match history. An
  online model such as OpenSkill can update just the players in the latest
  match. Elo is a simpler option for intact teams or head-to-head games.
  [Runtime benchmark](https://github.com/cesaregarza/loopr/blob/main/benchmarks/benchmark_rank_entities.py)
- **Match forecasts.** Compare forecasts against your current method on the
  same later matches using the expected lineups. Evaluate log loss or Brier
  score. For an individual leaderboard, use a target such as independent
  selections or later results after roster changes. [Validation guide](validation-harness.md)
