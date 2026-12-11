# A one-parameter forecast for the lineup fit

## Protocol fixed before the evaluation

Start at PR #4, revision `c16b14e`. Test whether the trained whole-lineup contrast improves team forecasts beyond simply assigning each debutant an average rating. The individual ranking algorithm and its regularization are fixed.

Use the original SendouQ one-parameter Bradley–Terry probability and calibration rule for every competitor. Fit one slope in [0.1, 10] per dataset and method on earlier games, with no intercept, weighting, or ranked-player filter. Compare the following team-strength inputs.

| Method | Pre-match input |
| --- | --- |
| PageRank, original | Sum exponentiated PageRank scores for ranked players, skipping the rest |
| Lineup, original | Same sum using the PR's individual lineup ratings |
| PageRank or lineup, neutral | Same sum, giving each unseen player the neutral log rating zero |
| Player contrast | Difference of the fitted mean player coefficients with unseen players at zero, scaled by the square root of the harmonic mean of the sides' sizes |
| Full contrast | Player contrast plus the fitted coefficients for the exact two rosters, with opposite signs |
| Team record | Log win/loss ratio with one prior win and loss, by franchise in cricket or exact roster in simulation |
| Coin | Probability one half |

The two contrast methods use the same log-strength units on both sides. Apply the configured inactivity multiplier to players and, for the full contrast, to a roster since its last positive-weight game. A new roster has coefficient zero. All alternatives use the same cutoffs, resolved data, weights and players. Neither missing roster information nor pre-match team form may use target-game player lists or outcomes.

Use fresh simulation seeds 6501–6512. Existing fixtures provide additive recurring squads, squad chemistry, random lineups, weakest-player outcomes and independent coin flips. Add a stress case on the recurring schedule with all 16 debutants' latent abilities shifted down by 0.75, with outcome RNG seeded by schedule seed + 4,000,000. Use three earlier development seeds 6201–6203 for code checks. The first 30 days supply history, days 30–59 calibrate, and days 60–119 test. Each ten-day fit excludes every match on or after its cutoff. Report test loss and Brier, groups with any unseen player, groups with all players ranked, groups with only debutants on at least one side, and coverage of players with one to four prior appearances.

Use two independent real competitions, Cricsheet's men's and women's Big Bash leagues. In each, use Australian seasons starting in July 2018 through June 2021 for initial history, July 2021 through June 2023 for calibration and July 2023 through June 2025 for evaluation. Fit at half-month cutoffs using only earlier rows. The forecast lineup is each franchise's last reported roster before the window. A missing roster gives every lineup method 0.5. Use decisive games with complete historical rosters. Archive hashes and omissions will accompany the results. [Cricsheet downloads](https://cricsheet.org/downloads/) and [data licensing](https://cricsheet.org/licensing/).

The primary comparison averages the recurring-squad and chemistry regimes, giving the two regimes equal weight within each paired seed. Include the public full contrast if its mean log-loss gain against the lineup neutral baseline is at least 0.01, the paired 95% intervals for log loss and Brier both favor it, and mean fully-known loss improves. Additional checks require a fair-coin loss increase below 0.01 and less than 0.01 loss increase relative to the existing lineup forecast in each cricket league. Other outcomes are reported regardless of sign. A real forecasting improvement requires paired 95% intervals below zero for both proper losses against both original ranking baselines on the pooled league comparison. Report the team-record comparator separately. Use 5,000 paired resamples of full seeds or half-month windows within each league, weighting leagues equally. Make no changes to player rankings or the default method.
