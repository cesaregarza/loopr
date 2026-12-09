# Forecasting with incomplete lineups

`bt_matchup_margin(log_scores, side_a, side_b)` is an optional input to a one-parameter Bradley–Terry forecast. It works with the log scores from either PageRank or the lineup ranker. Each listed player contributes `exp(score)` to their team, including one unit for a player without a rating. A team of four debutants therefore has strength four. Equal-size teams composed entirely of debutants receive a 50–50 forecast. Each side must have an expected roster. A side with zero known names and zero known roster slots has insufficient input for this helper.

The margin is the difference of the teams' log strengths, using the original SendouQ team-strength floor. The implementation computes it in log space. At a fixed temperature, previously rated players produce the original BT forecast. Fitting a new temperature with missing slots present can also change subsequent forecasts on fully known teams.

## Using a fitted slope

Construct each historical margin using a ranking fit strictly before its game and the lineup available at forecast time. Fit the temperature on a calibration period earlier than the evaluation matches. Pass log scores with their neutral point at zero. The default `rank_entities` output has this scale. When using a configuration that returns positive strength ratios, take the logarithm first.

```python
from scipy.special import expit
from loopr import bt_matchup_margin

def probability_of_a(rankings, expected_a, expected_b, fitted_alpha):
    log_scores = dict(rankings.select("entity_id", "score").iter_rows())
    margin = bt_matchup_margin(log_scores, expected_a, expected_b)
    return float(expit(fitted_alpha * margin))
```

## Independent rookie confirmation

Twelve fresh schedules introduced eight players every 20 days, including during calibration. Each synthetic row below covers 5,760 test games. Both aggregation rules received one separately fitted temperature from the same 2,880 preceding calibration games. Each team used the same existing player rankings. Reported log loss is uncapped unless marked otherwise. [Frozen confirmation protocol](bt-rookie-protocol.md).

| Entrant skill, lineup rankings | Original log loss | Neutral log loss | Original Brier | Neutral Brier |
| --- | ---: | ---: | ---: | ---: |
| Average | 3.0720 | **.6084** | .2371 | **.2103** |
| Lower by 0.75 | 2.5877 | **.5698** | .2075 | **.1939** |
| Higher by 0.75 | 3.7202 | **.5899** | .2408 | **.2024** |

In the average-skill case the paired loss difference was −2.464 (95% interval −2.832 to −2.102), and the Brier difference was −.0268 (−.0319 to −.0214). There were 2,947 unseen player slots out of 46,080, 34 slots with one to four prior appearances, and 465 games with an all-rookie side. Even the upstream evaluator's clipped log loss fell from **1.9431 to .6084**. Using PageRank scores, uncapped log loss fell from .7454 to .6039 and Brier from .2600 to .2085. Intervals resample entire schedules 5,000 times.

### How much comes from calibration?

The original SendouQ bounded fitter returned a slope of 2.1704 for the average-skill simulation with missing players skipped. Its own clipped calibration loss was 1.5837 at that slope. At the lower bound of 0.1 it was **.7279** on the same calibration rows. The clipped loss can have flat regions once extreme predictions saturate. The routine's returned slope did not minimize even its clipped objective on this sample. The vectorized benchmark was checked against the upstream fitter and probability function. [Upstream fitter](https://github.com/cesaregarza/sendouq_analysis/blob/5cf07b4f5bd45a797ce25acb25e3a5c74d7db6ed/src/rankings/evaluation/loss.py) and [probability map](https://github.com/cesaregarza/sendouq_analysis/blob/5cf07b4f5bd45a797ce25acb25e3a5c74d7db6ed/src/rankings/analysis/transforms.py).

As a secondary check after the test, fit the same single slope by minimizing uncapped log loss on the earlier calibration games. Its derivative is monotone, so an endpoint check and a bounded root solve suffice. On the average-skill test set, the original roster rule then scored **.7518** and the neutral rule **.6084**, a paired difference of −.1434 (−.1615 to −.1260). The Brier scores were .2630 and .2103. The size of the original headline loss gap depends on calibration. The smaller advantage survives this check and both shifted entrant populations.

### Real team outcomes and controlled missingness

The Caribbean Premier League sample contained 256 decisive games through 2025. Six games had no outright winner. There were 97 initial games, 63 calibration games from 2021–22 and 96 test games from 2023–25. Each forecast used the franchise's latest roster from strictly before its half-month cutoff. Two test games lacked a prior roster and received 0.5 for both methods. All 2,090 available unmasked test slots had appeared before, including 311 with one to four prior appearances.

| Same 96 CPL outcomes, lineup rankings | Original loss / Brier | Neutral loss / Brier |
| --- | ---: | ---: |
| Available historical roster identities | .69218 / .24952 | .69218 / .24952 |
| Preregistered identity masking | .91216 / .30836 | **.69167 / .24926** |

The stress test deliberately hid 446 forecast slots, including every player on a side in 14 games. It retained the real outcomes and training records. Its paired change was −.2205 in log loss (95% interval −.3401 to −.1026) and −.0591 in Brier (−.0925 to −.0248), resampling whole half-month windows. The unmasked archive provides no natural debutant test because the lineup proxy comes from an earlier match. A fair coin scores .69315 and .25. The measured benefit is avoiding confident errors under missing identity information.

## Whole-lineup forecast experiment

We also tested a more ambitious forecast that uses the signed whole-lineup contrast and fitted recurring-roster coefficients, with the same one-parameter BT map. It remains a research comparator. Twelve different reserved seeds (6501–6512) and two previously unused leagues tested the rule selected before any of these outcomes were scored. [Frozen comparison protocol](lineup-forecast-protocol.md).

| Held-out schedule | Original lineup loss | Neutral missing players | Player contrast | Full roster contrast | Team record |
| --- | ---: | ---: | ---: | ---: | ---: |
| Recurring squads | 2.7199 | .5861 | .5840 | **.5716** | .5916 |
| Squads with persistent chemistry | 2.9493 | .5540 | .5499 | **.5154** | .5320 |
| Shuffled players | .6642 | .6059 | .5930 | .5930 | .6931 |
| Weakest-player outcomes | 2.6028 | .6070 | .5943 | **.5759** | .5896 |
| Weaker debutants | 1.4918 | .5473 | .5467 | **.5359** | .5627 |
| Fair-coin outcomes | .7330 | .6931 | .6933 | .6932 | .6933 |
| Men's Big Bash, 80 games | .7136 | .7136 | .7236 | .6984 | **.6866** |
| Women's Big Bash, 98 games | .6990 | .6990 | .6990 | .7109 | **.6874** |

On the primary recurring and chemistry simulations the full contrast gained .0266 log loss over the neutral control (paired interval .0207 to .0332), including a .0288 gain on games with every player rated. Its Brier improvement was .0102 (.0078 to .0130). However, the women's Big Bash loss increase of **.01187** exceeded the prespecified maximum of **.01000**. Across the two leagues a smoothed team win/loss record beat the full player-and-roster model by .0177 log loss (.0054 to .0321). All 178 real test games had prior roster information for both sides. These outcomes support the decision to withhold the full matchup model from the public API.

Both Big Bash samples used July 2018–June 2021 for history, July 2021–June 2023 for calibration, and July 2023–June 2025 for testing. The men's sample had 376 decisive games and nine omissions. The women's sample had 356 decisive games and 22 omissions. These samples provide team outcomes. Real individual skill and Splatoon outcomes were unavailable in this evaluation.

## Reproduce

Use this PR checkout and an installed copy of the package. The verified replay used Python 3.12, NumPy 2.5.5, Polars 2.2.0 and SciPy 1.18.1. The scripts emit chronological forecasts, coverage, temperatures, uncapped and clipped log loss, Brier scores and paired intervals. The confirmation also writes `calibration-sensitivity.json`. Omitting archive arguments runs the synthetic portions.

```bash
export POLARS_MAX_THREADS=1 OPENBLAS_NUM_THREADS=1
python benchmarks/benchmark_lineup_forecasts.py --phase reserved --verify-api \
  --bbl bbl_json.zip --wbb wbb_json.zip --out results/comparison
python benchmarks/confirm_rookie_bt.py --cpl cpl_json.zip --out results/confirmation
PYTHONPATH=/path/to/sendouq_analysis/src python benchmarks/verify_lineup_bt.py \
  results/confirmation --out results/confirm-sendou.json \
  --methods pagerank pagerank_neutral lineup_sum lineup_neutral
```

Cricsheet supplies the three JSON archives under the Open Data Commons Attribution License 1.0. These are the snapshots used in this study. [Cricsheet match data](https://cricsheet.org/downloads/) and [license](https://cricsheet.org/licensing/).

| Archive | SHA-256 |
| --- | --- |
| [Men's Big Bash](https://cricsheet.org/downloads/bbl_json.zip) | `595c49d0ef42ac9a1f13379487a5a2f17f5f30500f69ade5c586d092daeac5c3` |
| [Women's Big Bash](https://cricsheet.org/downloads/wbb_json.zip) | `107fa531320e994b36d9b6d4d1866a78af367300cb5b9a5ee5da9a87b81cd57f` |
| [Caribbean Premier League](https://cricsheet.org/downloads/cpl_json.zip) | `7faf3a13d85f9f33e9533c69b252a20052171868ea772b08fdfa5bd833f074c9` |
