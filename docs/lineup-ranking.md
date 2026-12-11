# Individual rankings from whole lineups

Use `rank_entities(matches, participants, appearances=appearances, method="lineup")` or `loopr rank --method lineup` to estimate individual contributions to team results. PageRank is the default. Both paths use the same resolved appearances, weighted matches, activity rules and component policies. Match-impact diagnostics and `include_teammate_score` apply to PageRank fits.

## What the model learns

A game contributes one observation. Let the winner and loser lineups have sizes $a$ and $b$, and set $h=\sqrt{2ab/(a+b)}$. The player columns of its row $x_m$ have entries $h/a$ for winners and $-h/b$ for losers. This gives both sides equal total influence when their sizes differ. For every exact multi-player roster observed in at least two positive-weight training games, add one column with $+1$ when that roster wins and $-1$ when it loses. Recurrence uses player identities across events. Reversing a team's recorded player order keeps its roster identity.

With existing game weights $w_m$, fit player and roster coefficients jointly by minimizing

$$
\sum_m w_m(1-x_m^\top\theta/2)^2+\|\theta\|_2^2.
$$

For one-on-one games, $X^\top W X$ is the weighted comparison-graph Laplacian. For team games the same equations connect substitutions, opponents and teammates through the signed match rows. The sparse LSMR solve works directly on those rows. The shared event-strength stage still uses Tick-Tock when enabled.

The reported score is the player's coefficient after inactivity decay. A score of zero is neutral. With `apply_log_transform=False`, the output is its exponential. Roster coefficients absorb repeatable team effects and stay internal. Two players with identical participation histories have identical fitted coefficients. Individual ordering within that pair requires games in which their participation differs.

## How much evidence separates two players?

After either public ranking method, use the same engine to inspect a pair in its fitted history.

```python
from loopr import LOOPREngine

engine = LOOPREngine(now_ts=cutoff)
rankings = engine.rank_entities(matches, participants, appearances=appearances)
pair = engine.lineup_pair_support(player_a, player_b)
print(pair.games_a, pair.games_b, pair.distinguishing_games)
print(pair.same_component, pair.remaining_variance_fraction)
```

The counts use positive-weight games and the signed player coefficients in the lineup model. A game distinguishes the pair when these coefficients differ. Two teammates who always play together can have hundreds of games apiece and zero distinguishing games. Their remaining variance fraction is 1.0. Lower fractions indicate more evidence for their skill difference under the model. A fraction of 0.5 means that half of the original variance remains. The probability of getting the ordering right requires separate calibration. For separate positive-weight components the fraction is `None`, because their relative level has no observed link.

The calculation uses the most recent fit's resolved appearances, tournament weights, time weights and component policy. It measures the player-coefficient contrast before inactivity decay, with the unit ridge penalty and recurring full-squad coefficients. This measures lineup evidence even when the displayed scores come from PageRank. For the signed design $X$, match weights $W$ and player contrast $c=e_a-e_b$, the fraction is $c^T(I+X^TWX/4)^{-1}c/(c^Tc)$. The first query prepares sparse columns and component labels. Further queries share that preparation and each supported contrast uses at most one sparse solve.

## Reserved simulations

Each of 12 reserved schedules (seeds 2901–2912) had 960 four-on-four games over 120 days. Latent player skills were fixed. Forty-eight players were available through day 59, and 16 made their debuts from day 60. Six ten-day evaluation windows covered days 60–119. Each fit used games strictly before the window. Spearman correlation and teammate pair ordering were scored against the simulator's hidden player skills. Tied pair predictions received half credit.

| Outcome and schedule | PageRank | Teammate adjustment | Joint player BT | Player-only linear | Lineup with squad effects |
| --- | ---: | ---: | ---: | ---: | ---: |
| Recurring squads, additive skill | .534 | .591 | .700 | **.708** | .695 |
| Recurring squads with chemistry | .435 | .485 | .594 | .616 | **.659** |
| Shuffled lineups | .818 | .824 | **.847** | .846 | **.847** |
| Weakest player drives result | .350 | .377 | .431 | **.433** | .432 |
| Independent coin flips | .052 | .046 | .028 | .028 | .026 |

The recurring schedule used the intact original squads in 75% of games. The chemistry case added a fixed independent strength to each intact squad. The weakest-player control used a win logit of 1.5 times the difference between each side's weakest latent skill. The random schedule redrew both teams each game. A fair coin determined the outcomes of the null control.

On the primary recurring-squad schedule the selected model gained **0.103 Spearman** over the teammate-adjusted score (paired 95% interval **0.078 to 0.128**). Within-squad pair ordering rose from 72.32% for PageRank and 72.68% for the adjustment to **74.42%** for the lineup model. The gain over the adjustment was 1.74 percentage points (0.73 to 2.75). With chemistry, the Spearman gain over the adjustment was **0.174** (0.144 to 0.203). These are simulated individual skills. The real games below provide outcomes at team level.

### How the model was selected

The development comparison used seeds 2601–2603. The two alternatives used the same linear fit, with or without squad effects. The nonlinear reference fit the unit-ridge player Bradley–Terry objective on the same whole-lineup contrasts. The selection rule required at least 0.01 gain in mean correlation across recurring squads and chemistry for the additional roster coefficients, with at most 0.01 loss on shuffled lineups. The nonlinear reference needed a 0.015 advantage over the best linear method to take precedence. The two-regime development means were 0.6274 (player-only), 0.6667 (squad effects) and 0.6114 (nonlinear). The shuffled-lineup difference between the linear fits was 0.0003.

The method was frozen before running the reserved seeds. The release criterion for the optional method was a gain of at least 0.03 over the teammate adjustment on recurring squads, with the paired interval above zero. All intervals use 5,000 paired bootstrap samples with seed 20261209. Sampling units are entire simulation seeds or real half-month forecast windows.

## Forecasts through the one-parameter BT harness

Each team strength is the sum of exponentiated scores for its ranked players. The forecast is the logistic function of $\alpha(\log S_A-\log S_B)$ with a strength floor of $10^{-12}$. Each method and dataset fitted one temperature in [0.1, 10] on the same earlier games, with equal weight and no intercept. Synthetic calibration covered days 30–59 (2,880 games per regime), followed by 5,760 held-out games per regime. The table gives uncapped log loss and Brier score. The benchmark also reports the original evaluator's log loss with a probability floor of $10^{-15}$. [SendouQ BT probability](https://github.com/cesaregarza/sendouq_analysis/blob/5cf07b4f5bd45a797ce25acb25e3a5c74d7db6ed/src/rankings/analysis/transforms.py) and [calibration code](https://github.com/cesaregarza/sendouq_analysis/blob/5cf07b4f5bd45a797ce25acb25e3a5c74d7db6ed/src/rankings/evaluation/loss.py).

| Held-out games | PageRank loss / Brier | Teammate loss / Brier | Lineup loss / Brier |
| --- | ---: | ---: | ---: |
| Recurring squads | 1.5762 / .21985 | 1.4763 / .21919 | 3.0093 / .22571 |
| With squad chemistry | 1.7028 / .19518 | 1.5840 / .19493 | 3.4932 / .20554 |
| Shuffled lineups | .6943 / .22312 | .6601 / .21999 | .6502 / .21371 |
| IPL 2024–25 | .69461 / .25073 | .69534 / .25108 | .69289 / .24987 |

The original evaluator's clipped loss also got worse on recurring squads, from **1.4779 to 1.4972**. The harness skips unrated players. Of 46,080 forecast player slots, 2,025 were unseen and 18 had one to four prior appearances. In 345 test games at least one side had zero rated team strength. An all-rookie side won 153 games against a side with positive rated strength. Calibration on veteran squads chose temperatures of 1.326 for PageRank and 3.152 for the lineup score. This amplifies errors at the strength floor. On the 5,186 entirely rated games, log loss still increased from 0.5844 to 0.5961.

### Real team outcomes

The IPL sample included 347 decisive games with reported players. Six games without an outright winner were omitted. Initialization used 133 games from 2021–22 and calibration used 73 from 2023. The 141 test games span 2024–25. At each half-month cutoff, the player ranking used only earlier games. The fitted 2023 temperature was frozen for every 2024–25 forecast. Each franchise used its latest roster reported before that cutoff. This avoids using substitutions or appearances learned during the target game. Three test games lacked a prior roster for at least one recorded franchise name and received 0.5 for all methods. The 3,342 available prior-roster slots included 257 with one to four earlier games and zero with no earlier appearance.

All five calibrated temperatures hit the lower bound. The lineup model's paired difference from PageRank was **−0.00172** in log loss (95% interval **−0.00515 to +0.00144**) and **−0.00086** in Brier (**−0.00256 to +0.00072**). An even forecast gives 0.69315 and 0.25. This sample cannot establish a forecasting advantage. The sport, last-known rosters and absence of real individual skill labels limit what transfers to Splatoon. The team outcome data come from Cricsheet under ODC Attribution 1.0. [Cricsheet IPL JSON](https://cricsheet.org/downloads/ipl_json.zip) and [data license](https://cricsheet.org/licensing/).

A subsequent independent experiment tests neutral inputs for unrated players and the full trained matchup contrast. [BT forecast results](bt-matchup-forecasts.md).

## End-to-end time

This first measurement predates the tournament graph optimization below. The table gives median milliseconds for the public one-shot API using the default event-strength calculation and actual appearances. Each method had one warm-up and eight timed calls. The order alternated within the PR. The exact main revision ran separately in the same environment. Wall time includes input validation, event weighting, connectivity, player scoring and output construction.

| Frozen history | Games | Players | Main PageRank | PR PageRank | PR lineup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Recurring squads, seed 2901 | 880 | 64 | 317 | 337 | 293 |
| Shuffled lineups, seed 2901 | 880 | 64 | 279 | 277 | 268 |
| Final IPL cutoff | 345 | 370 | 116 | 74 | 77 |

The timing runs are local to an AMD EPYC 9V74 Linux environment, with one Polars and one OpenBLAS thread. PageRank scores on the three histories agreed with main (`ef52713`) within $9\times10^{-16}$. The two PR methods were close on the IPL fixture, where the lineup fit was slightly slower. The evidence for the optional method is strongest for simulated individual ordering.

### Reusing registered matchups during tournament weighting

Tick-Tock expands each distinct event, winning team and losing team into directed player pairs once per fit. Each iteration still calculates each game's own recency and tournament weight, sums those weights for the same registered matchup, and updates the player edges. The final player fit still receives every individual match and its resolved appearances.

The table compares the public `rank_entities` call to the preceding PR revision (`2206bf9`). Times are median milliseconds across ten alternating measurements per revision after one warm-up, on a single CPU core with one Polars and one OpenBLAS thread.

| History | Games | Players | Lineup before → after (ms) | PageRank before → after (ms) |
| --- | ---: | ---: | ---: | ---: |
| IPL, final cutoff | 345 | 370 | 69.0 → 53.5 | 66.2 → 53.7 |
| Synthetic, 40 tournaments with 32 registered squads each | 6,400 | 512 | 133.3 → 109.4 | 111.0 → 90.7 |
| Recurring squads, distinct team ID for each four | 880 | 64 | 28.1 → 23.6 | 24.5 → 19.7 |
| Shuffled squads, distinct team ID for each four | 880 | 64 | 25.0 → 21.1 | 22.5 → 18.5 |
| Recurring squads, two team IDs per event | 880 | 64 | 263.5 → 22.4 | 291.6 → 22.7 |
| Shuffled squads, two team IDs per event | 880 | 64 | 257.8 → 22.7 | 245.6 → 20.7 |

Both team-ID encodings use the same seed, outcomes and per-game appearances. With only two team IDs, each registered roster pools many players across the event. Those fixtures save the most repeated pair expansions. On the 6,400-game schedule, each tournament samples 128 of 512 players into squads of four using seed 7409.

Peak process memory was measured separately as the median of three fresh Linux processes per revision. It fell from 143 to 135 MiB on the 6,400-game schedule, from 137 to 134 MiB on IPL, and from 257 to 117 MiB on the recurring two-ID fixture. The two distinct-team-ID fixtures stayed within 1 MiB of their baselines.

Across 57 histories, both methods kept the same player order in all 114 fits (14,442 individual scores). The maximum absolute score difference was below 4.6e-11. The maximum tournament-weight difference was below 4.5e-16. A further 33 Tick-Tock runs with partial initial weights and a non-default influence exponent matched iteration counts and convergence flags across 86 iterations.

## Reproduce

Run from the PR checkout with the package installed. The reported data run used Python 3.12, NumPy 2.5.5, Polars 2.2.0 and SciPy 1.18.1. Download the IPL JSON archive above if including the real comparison. Its SHA-256 for this run was `46ff2f5e41147510a55502e52ea8761b216a319974cad907d6ff2d8c2d4be495`. Omitting `--ipl-zip` runs the synthetic controls alone.

```bash
export POLARS_MAX_THREADS=1 OPENBLAS_NUM_THREADS=1
python benchmarks/benchmark_lineup_rankings.py --phase dev --out results/dev
python benchmarks/benchmark_lineup_rankings.py --phase reserved --verify-api lineup_effects \
  --ipl-zip ipl_json.zip --out results/reserved
python benchmarks/benchmark_lineup_timing.py --registered-rosters --ipl-zip ipl_json.zip --out results/timing.json
```

The reserved run writes fitted summaries, paired intervals and match-level forecast inputs and probabilities. The `lineup_effects` benchmark column corresponds to the public `method="lineup"`. The benchmark's `lineup` column is the player-only comparison. With verification enabled, every public lineup fit is also checked against independently built dense normal equations. On all 556 fits, the largest absolute score difference was $7.2\times10^{-10}$. The upstream replay checked 30 fitted temperatures and 144,705 held-out probabilities. The largest probability difference was below $9\times10^{-11}$. To repeat it, use a checkout of SendouQ at the revision linked above.

```bash
PYTHONPATH=/path/to/sendouq_analysis/src python benchmarks/verify_lineup_bt.py \
  results/reserved --out results/sendou-replay.json
```
