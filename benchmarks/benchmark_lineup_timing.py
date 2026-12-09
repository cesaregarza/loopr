"""Measure complete, public ranking calls on the same frozen match histories."""

import argparse
import json
import logging
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter

from lineup_fixtures import (
    fit_frames,
    ipl_windows,
    read_ipl,
    simulate_squads,
    synthetic_windows,
)

from loopr import rank_entities


def with_registered_rosters(games):
    """Give each distinct four its own team ID while preserving every appearance."""
    rosters = {tuple(sorted(side)) for game in games for side in (game.a, game.b)}
    ids = {roster: i for i, roster in enumerate(sorted(rosters))}
    return [
        replace(
            game, left=ids[tuple(sorted(game.a))], right=ids[tuple(sorted(game.b))]
        )
        for game in games
    ]


def workloads(archive, *, registered_rosters=False):
    regimes, _ = simulate_squads(2901)
    for name in ("mixed", "random"):
        cutoff, _, _, history, _ = list(synthetic_windows(regimes[name]))[-1]
        yield name, cutoff, history
        if registered_rosters:
            yield name + "-registered", cutoff, with_registered_rosters(history)
    if archive:
        games, _ = read_ipl(archive)
        cutoff, _, _, history, _ = list(ipl_windows(games))[-1]
        yield "IPL", cutoff, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ipl-zip", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--pagerank-only",
        action="store_true",
        help="Run on the base revision to check default scores and timings.",
    )
    parser.add_argument(
        "--registered-rosters",
        action="store_true",
        help="Also time synthetic schedules with a distinct team ID for each roster.",
    )
    args = parser.parse_args()
    logging.disable(logging.WARNING)
    results = {}
    for name, cutoff, history in workloads(
        args.ipl_zip, registered_rosters=args.registered_rosters
    ):
        matches, participants, appearances = fit_frames(history)
        methods = ["pagerank"] if args.pagerank_only else ["pagerank", "lineup"]
        elapsed = {method: [] for method in methods}
        scores = {}
        for repeat in range(9):
            order = methods if repeat % 2 == 0 else reversed(methods)
            for method in order:
                options = {} if method == "pagerank" else {"method": method}
                start = perf_counter()
                frame = rank_entities(
                    matches,
                    participants,
                    appearances=appearances,
                    now_ts=cutoff,
                    **options,
                )
                duration = 1000 * (perf_counter() - start)
                if repeat:
                    elapsed[method].append(duration)
                scores[method] = dict(frame.select("entity_id", "score").iter_rows())
        assert all(s.keys() == scores["pagerank"].keys() for s in scores.values())
        results[name] = dict(
            cutoff=cutoff,
            history=len(history),
            players=len(scores["pagerank"]),
            milliseconds=elapsed,
            pagerank_scores=scores["pagerank"],
        )
        print(
            name,
            len(history),
            {method: round(median(times), 3) for method, times in elapsed.items()},
        )
    args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
