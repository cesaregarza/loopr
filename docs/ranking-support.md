# Where an individual ranking holds up

A player can be in the largest connected component yet owe their entire rating
to one tournament. Run the [ranking support diagnostic](https://github.com/cesaregarza/loopr/blob/main/benchmarks/ranking_support.py)
to see how much of an individual leaderboard can be reproduced from different
events. It also measures agreement with individual labels when you have them.

## Run it on your league

From an installed checkout, the sample league takes this command. The cutoff
is one second after its final match.

```bash
python benchmarks/ranking_support.py \
  --matches examples/quickstart/matches.csv \
  --participants examples/quickstart/participants.csv \
  --appearances examples/quickstart/appearances.csv \
  --cutoff 1703520801 --top-k 5 10 --out support
```

Use the same neutral CSV or Parquet inputs as `loopr rank`. The cutoff is
exclusive UTC epoch seconds and sets the decay clock. Supply the rosters and
results that were available at that date. The script prefers `completed_at`,
falls back to `created_at`, counts undated matches separately and respects
`roster_created_at` when supplied. A creation time is a proxy for when a
result became available. The default fit uses the package's PageRank settings.
Select `--recipe sendou-180d` to reproduce the Splatoon runs below.

- **`players.csv`** gives each player's score, full-snapshot rank percentile,
  event and match counts, distinct opponents and teammates, recent match count,
  days since last match, and how their position moved across splits.
- **`stability.csv`** groups players by event count, match count, distinct
  opponents, full-snapshot rank depth, and event count within rank depth.
  `both_fraction` counts who had scores in both halves. `stable_fraction`
  also requires rank movement within the chosen tolerance. Missing players
  stay in the denominator. `median_move_pp` uses only comparable players.
- **`summary.json`** records the configuration, coverage, event band meeting
  the chosen rule, and overlap of the two independently built top lists.
  **`peer_agreement.csv`** gives labelled-player coverage, usable pairs,
  agreement, and optional paired differences against a supplied baseline.

## How the test works

Order events by their first observed match and randomly send one of each
adjacent pair to each half. Refit the entire model, including tournament
strength, separately on both halves. Repeat 32 times with a fixed seed.
Within each split, compare percentile positions among the same players who
received a score in both halves and in the full fit. Zero is the top.
Tied scores occupy a range of ranks. The movement calculation uses the
largest separation allowed by those ties. Players with no comparable rank
cannot count as a success. The largest-component policy applies to every fit.

Choose the tolerance for the decision you actually make. The default counts
a success within 10 percentile points. The example rule looks for an event
band where at least 80% succeed even at the 10th percentile of split results,
with at least 30 players in that band and each higher observed band. A blank
threshold means the tested bands offer insufficient evidence for that rule.
Change `--tolerance-pp`, `--target`, `--min-players`, and `--event-bands` for
your use. The spread across splits describes sensitivity to which events
were available. Rank bands formed from the full fit can make extreme
percentiles look particularly stable. For a top-100 invitation list, use
`--top-k 100`. Each half chooses its own 100 players, with fractional credit
for ties at the boundary.

For external validation, pass `--labels labels.csv` with `entity_id` and
binary `passed`, plus optional `stratum` and `baseline_score`. Freeze any
baseline at the same cutoff. Within each band and stratum, compare every
passing candidate with every failing candidate and give ties half credit.
Unscored candidates are counted in the coverage audit. Both methods use the
same scored candidates. The 95% intervals resample players, keeping all
their rows together. Intervals are omitted when fewer than five different
passers or failers contribute, or fewer than 90% of draws contain a usable
pair. These intervals are pointwise and describe the labelled pool.

## Splatoon results

The January 29, 2026 snapshot contains **28,647 decided matches, 665 events
and 5,518 players**. Every player was in the main component. The top 5% had
a median of 26 tournaments and 336.5 distinct opponents. The bottom quarter
had medians of 3 tournaments and 44 opponents. Most matches in the source
use event rosters to infer appearances, so unrecorded substitutes affect
both the ranks and these counts. [Source data and participation audit](https://github.com/cesaregarza/sendouq_analysis/blob/f0656220fcd8c3db61c9f7cad408b0d5a1be92a3/analysis/part1/output/evaluation_manifest.json)

| Full-leaderboard band | January players | Ranked in both halves | Within 10 percentile points | November within 10 points |
| --- | ---: | ---: | ---: | ---: |
| Top 5% | 276 | 94.7% | 84.9% | 84.9% |
| 5–25% | 1,104 | 57.7% | 40.5% | 40.3% |
| 25–50% | 1,379 | 49.8% | 25.4% | 26.3% |
| 50–75% | 1,379 | 59.6% | 22.7% | 24.0% |
| Bottom quarter | 1,380 | 59.0% | 24.1% | 18.9% |

The independently selected top-100 lists shared **67 players on average** in
January and **71** in November. All 1,729 January players who appeared in
only one event necessarily lacked a second history to test.

With 4–7 tournaments, 92.8% of January players were ranked in both halves,
and 40.2% stayed within ten points. At 16–31 tournaments those figures were
100% and 60.8%. At 32+ they were 100% and 76.0%. No predeclared event band
met the 80% rule in either snapshot. An **exploratory** split of the 32+
band at 64 events found 85.9% stability among 129 January players and
87.5% among 105 November players. Even the 10th-percentile split reached
82.9% and 83.9%, respectively. These snapshots overlap. A later season or
another league would be needed to confirm that candidate boundary.

The November 16, 2025 fit used only the 25,637 earlier matches. Restricting
peer comparisons to the same Plus tier and nomination status gave **61.5%**
agreement over 3,500 pairs, against **49.3%** for the frozen conservative
OpenSkill score. Among candidates with 32+ events it was **62.2% vs 44.4%**
over 1,474 pairs (paired difference +17.8 percentage points, 95% interval
+6.8 to +29.4). The January fit agreed with the subsequent February vote on
71.1% of 5,457 comparable pairs overall. Only two November and six February
labelled players fell in the bottom half. Neither round supplied a comparable
pass/fail pair there. Its skill ordering remains unvalidated by these votes.
[Published November comparison](https://github.com/cesaregarza/sendouq_analysis/blob/f0656220fcd8c3db61c9f7cad408b0d5a1be92a3/analysis/part1/output/tables/plus_methods.csv) · [Archived February results](https://web.archive.org/web/20260225033145/https://sendou.ink/plus/voting/results)

To replay November, put `resolved_matches.parquet`, `players.parquet` and
`plus_common_candidates.parquet` from the published export in one directory.
The adapter projects numeric identifiers and copies the historical OpenSkill
score only into the label table. [Match tables](https://github.com/cesaregarza/sendouq_analysis/tree/f0656220fcd8c3db61c9f7cad408b0d5a1be92a3/analysis/part1/output/intermediate) · [November label table](https://github.com/cesaregarza/sendouq_analysis/blob/f0656220fcd8c3db61c9f7cad408b0d5a1be92a3/analysis/part1/output/tables/plus_common_candidates.parquet)

```bash
python benchmarks/prepare_sendou_support.py --source public-export --out inputs
python benchmarks/ranking_support.py \
  --matches inputs/matches.parquet --participants inputs/participants.parquet \
  --appearances inputs/appearances.parquet --recipe sendou-180d \
  --cutoff 1763251200 --labels inputs/november-labels.csv --bootstrap 2000 --out november
```

For the full archive use `--cutoff 1769644800`. The converter can also take
`--february-votes` with a recovered votes CSV to generate `february-labels.csv`
for that snapshot. To reproduce the exploratory comparison, add
`--event-bands 1 2 4 8 16 32 64`.
