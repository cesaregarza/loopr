# Running a league

## Rank pickup games

Save one row per game, listing the winners first. Use `|` between players.
Dates are optional for the file as a whole. This example spans two days.

```csv
date,winners,losers
2025-06-01,Alice|Bob,Charlie|Dave
2025-06-01,Alice|Charlie,Bob|Dave
2025-06-02,Alice|Dave,Bob|Charlie
```

```bash
loopr check matches.csv
loopr rank matches.csv --output rankings.csv
```

The check flags missing rosters, disconnected pools and teammates who
never played apart. Add [`--show-groups`](when-to-use-loopr.md#find-inseparable-teammates)
to see who shared every appearance. Use [pair comparisons](#explain-a-players-rank)
for close decisions.

## Run a weekly tournament series

1. Append the event's results to the season tables. Keep player IDs stable.
   Assign fresh group IDs within an event when teams get redrawn. Record
   [substitutions](getting-started.md#rank-a-tournament) using appearances.
2. Decide in advance which rule sets count. A casual side event may test
   different skills. Event weighting cannot infer the players' motivation.
3. Run `loopr check`, inspect warnings and rebuild once after the event.
   Use `--component-policy error` to stop if the schedule splits into pools.
4. Save the board, inputs, settings, version and cutoff. Serve that file
   between events. Check [top-list stability](ranking-support.md) before
   using a hard cutoff for prizes or invitations.

Each fit reads the supplied history, reconstructs the comparison graph and
solves for scores again. A small data change can propagate beyond the latest
participants. Running this after every match can cost much more than incremental
Elo or OpenSkill updates. If matchmaking must respond immediately, use an
online rating for the queue and compute tournament standings separately.

## Rebuild a past leaderboard

`as_of` excludes games **at or after** the cutoff and sets the clock for decay.
The following fit uses June 1 only. June 2 starts at midnight UTC.

```pycon
>>> from loopr import rank_players
>>> games = [
...     (["Alice", "Bob"], ["Charlie", "Dave"], "2025-06-01"),
...     (["Alice", "Charlie"], ["Bob", "Dave"], "2025-06-01"),
...     (["Alice", "Dave"], ["Bob", "Charlie"], "2025-06-02"),
... ]
>>> rank_players(games, as_of="2025-06-02")["matches"].to_list()
[2, 2, 2, 2]

```

Use `loopr rank matches.csv --as-of 2025-06-02` for the CSV above. The same
flag works with the table inputs and `loopr check`. In Python, pass `as_of`
to `rank_entities` or the `LOOPREngine` constructor. `now_ts` sets the decay
clock only and includes later matches if you pass them.

Keep a historical copy of registrations and other inputs known at the cutoff.
Dates cannot recover an overwritten roster or identify a future substitution
if you only have a final team sheet. See [time handling](reference.md#dates-and-cutoffs).

## Explain a player's rank

Fit once with the event tables. Here Ada is player 1 and Fern is player 6.

```pycon
>>> from loopr import LOOPREngine
>>> from loopr.example_data import build_quickstart_frames
>>> league = build_quickstart_frames()
>>> engine = LOOPREngine(now_ts=1703520800)
>>> board = engine.rank_entities(
...     league["matches"], league["participants"], appearances=league["appearances"]
... )
>>> ada = engine.explain_player(1)
>>> ada["player_rank"], ada["wins"], ada["losses"], ada["events"]
(15, 4, 6, 4)
>>> pair = engine.compare_players(1, 6)
>>> pair["b"]["player_rank"], pair["support"].distinguishing_games
(7, 17)
>>> pair["score_gap"] < 0
True

```

In 17 matches the players opposed each other or only one took part.
A difference in rank alone cannot tell you how much evidence separates
them. For the default PageRank fit, `engine.explain_player(1, impacts=3)`
also returns a table of [match impacts](analysis-and-diagnostics.md).
That extra calculation can be expensive.

## Why an idle player's score can change

Imagine a strong newcomer, Nova, using a fresh account. Ada loses to Nova
and stops playing after three games. Hold the clock fixed and add three
more games without Ada. Compare what happens if Nova wins all three or
loses all three.

```pycon
>>> from loopr import rank_players
>>> import polars as pl
>>> first = [
...     (["Nova", "Kai", "Bo"], ["Ada", "Sol", "Rio"]),
...     (["Ada", "Bo", "Rio"], ["Kai", "Sol", "Eli"]),
...     (["Eli", "Kai", "Rio"], ["Bo", "Ada", "Sol"]),
... ]
>>> later = [
...     (["Nova", "Sol", "Eli"], ["Kai", "Bo", "Rio"]),
...     (["Nova", "Kai", "Rio"], ["Sol", "Eli", "Bo"]),
...     (["Nova", "Bo", "Eli"], ["Kai", "Sol", "Rio"]),
... ]
>>> def ada_score(history):
...     board = rank_players(history, now_ts=1700000000)
...     ada = board.filter(pl.col("player") == "Ada")
...     return ada["matches"].item(), round(ada["score"].item(), 3)
>>> ada_score(first)
(3, -0.334)
>>> ada_score(first + later)
(3, -0.309)
>>> ada_score(first + [(b, a) for a, b in later])
(3, -0.58)

```

Ada still has the same three matches. The later results change the estimated
strength of Nova and the other players who connect to Ada. The effect here
depends on the whole schedule. A score can move in either direction. LOOPR
doesn't link accounts, detect smurfs or refund a fixed number of points.
A saved leaderboard stays unchanged until you replace it.
