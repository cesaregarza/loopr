# Rocket League player rankings and fan votes

## Context

If you were drafting a team after the 2021–22 Rocket League Championship
Series, who would you pick first? A [community poll](https://www.reddit.com/r/RocketLeagueEsports/comments/wq7zfz/an_end_season_ranking_poll_of_players_by_region/)
asked fans to rank players by region. This gives us a way to check whether
a ranking built from 3v3 results agrees with how fans order individual players.

We froze ratings from **17,607 games involving 1,218 players** before the poll.
The models saw the lineups and results. We then compared their scores with the
[published regional top tens](https://www.reddit.com/r/RocketLeagueEsports/comments/wuvdvy/top_players_by_region_as_voted_on_by_reddit/).
The organizer published placements, so the comparison uses the final order
of each list. We cannot measure how often two voters agreed.

## Results

Within each region, take every pair of rated players on the fan list. Give a
model one point if it ranks the fans' preferred player higher, half for a tie
and zero for reversing the order. A complete top ten contributes 45 pairs.

| Region | Voters | Rated places | Pairs | LOOPR | OpenSkill conservative |
| --- | ---: | ---: | ---: | ---: | ---: |
| Europe | 195 | 10/10 | 45 | 72.2% | 72.2% |
| North America | 230 | 10/10 | 45 | 72.2% | 76.7% |
| Oceania | 76 | 10/10 | 45 | 81.1% | 61.1% |
| South America | 94 | 10/10 | 45 | 66.7% | 71.1% |
| Middle East and North Africa | 102 | 8/10 | 28 | 87.5% | 69.6% |
| Asia-Pacific North | 41 | 10/10 | 45 | 42.2% | 68.9% |
| Asia-Pacific South | 37 | 9/10 | 36 | 80.6% | 75.0% |
| Sub-Saharan Africa | 40 | 10/10 | 45 | 90.0% | 54.4% |
| **All rated pairs** | | **77/80** | **334** | **73.2%** | **68.4%** |

LOOPR agreed on 233 pairs and tied on 23, giving
`(233 + 23 / 2) / 334 = 73.2%`. OpenSkill agreed on 217 and tied on 23.
Giving each region equal weight yields 74.1% and 68.6% respectively.
Ordering by OpenSkill's mean instead of its conservative score gives 65.1%
across the 334 pairs.

### Can the results distinguish teammates?

Of 53 pairs who finished on the same three-player lineup, 23 shared every
recorded outcome. Both models tied all 23. For the other 30 pairs, LOOPR
agreed with the fans 19 times and OpenSkill 18 times. The clearest practical
limit is that more games with exactly the same teammates cannot reveal who
contributed more. [Check how often two players competed apart](../lineup-ranking.md#how-much-evidence-separates-two-players).

### Would the same players make the cut?

The organizer also ran a [global poll with 56 voters](https://www.reddit.com/r/RocketLeagueEsports/comments/x7graq/top_10_players_in_the_world_voted_by_some_of/).
Among 41 nominees, LOOPR put five of the fans' top ten in its own top ten.
OpenSkill put four there. Restricting the comparison to the ten players
the fans chose gives 65.6% and 54.4% agreement across their 45 pairs.
Selecting the top ten is a different task from ordering those already selected.

Fans volunteered to vote. Many pairs share a player, the same organizer ran
the polls, and the sample covers a single season near the top of the rankings.
These figures describe agreement in this sample. They cannot establish a
general advantage or tell us how the rankings perform farther down the field.

## How to repeat the comparison

1. Start with Dylan Monfret's [RLCS 2021–22 archive, version 28](https://www.kaggle.com/datasets/dylanmonfret/rlcs-202122)
   ([collection notes](https://github.com/Dyl-M/rlcs_data)). The ZIP has SHA-256
   `79fbbff82b29d6a0aa83e792a776239a69256bee869a0027d86f11cff5e2f3b2`.
   Join `main.csv` to `games_by_players.csv` and `games_by_teams.csv` by game ID.
   Of 17,797 game IDs, exclude 185 missing a replay or date, both records of
   a repeated replay and the [three flagged lineup cases](https://github.com/Dyl-M/rlcs_data/blob/main/data/public/note.txt).
   Require two distinct teams, six distinct players, matching team colors and
   winner flags, and a decisive score.
2. Keep only games played before August 16, 2022 at 00:00 UTC. Sort by game
   timestamp and then game ID. Treat each distinct trio as a group within its
   event and keep one player ID across events. All players fall in a single
   connected component.
3. Run the [PageRank method](../how-loopr-works.md) with a 180-day match
   half-life, a 180-day inactivity delay, inactivity decay rate 0.01, event
   exponent 1 and up to five tournament-strength iterations with
   `log_top_20_sum` influence. The original [LOOPR revision](https://github.com/cesaregarza/loopr/tree/ff295d835711ed25c38a2fb4986a69f598b87bb9)
   and the [updated implementation](https://github.com/cesaregarza/loopr/tree/1bbad5b43d7d4277ffeef7af72a35fc67be5a7e8)
   gave the same 1,218 scores to ten decimal places.
4. Run OpenSkill 6.2.0's default Plackett–Luce model on the same games,
   updating both trios after each game. Rank by mean minus three standard
   deviations. Round both models' scores to ten decimal places before
   counting ties.
5. Match handles within the player's region, checking spelling variants.
   Two Middle East and North Africa players had no matching season record.
   The remaining unmatched handle appeared only in another region. Exclude
   pairs with missing ratings. For the global comparison, use the organizer's
   nominee counts of ten each from Europe and North America, five each from
   Oceania, South America and MENA, and two each from the other three regions.

## Try this in your league

Before looking at any votes, pick the date, eligibility rules and decision
you care about. Freeze both rankings on the same earlier games. If the
decision is who advances, check how many invitees each system recovers.
If you need seeding, compare the order of pairs. Report how many candidates
had ratings and how often teammates tied. [Validation guide](../validation-harness.md)
