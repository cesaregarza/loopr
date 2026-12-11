"""Measure first and repeated public match-impact queries after a completed fit."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

from benchmark_loo_refits import Case, fit, queries, refit, schedule


def timings(players, repeats):
    team = 4 if players == 96 else 8
    matches = 256 if players == 96 else 5 * players // 2
    case = Case("rotating", players, team, matches)
    games = schedule(case, seed=509)
    mid, entity, _ = next(queries(case, games, seed=509))
    before, _, _ = refit(case, games)
    after, _, _ = refit(case, games, mid)
    truth = after[entity] - before[entity]
    for rep in range(repeats):
        methods = ("adaptive", "exact") if rep % 2 else ("exact", "adaptive")
        for method in methods:
            engine = fit(case, games)
            args = {"score_tolerance": 0.001} if method == "adaptive" else {}
            for query in ("first", "repeat"):
                start = perf_counter()
                result = engine.analyze_match_impact(mid, entity, **args)
                ms = 1000 * (perf_counter() - start)
                error = abs(result["delta"]["score"] - truth)
                assert error < (0.001 if args else 1e-10)
                yield dict(
                    players=players,
                    team=team,
                    matches=matches,
                    seed=509,
                    match=mid,
                    entity=entity,
                    rep=rep,
                    method=method,
                    query=query,
                    ms=ms,
                    error=error,
                    score_bound=result["internals"].get("score_error_bound"),
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--players", type=int, nargs="+", default=[96, 512, 1024, 2048])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.output.open("w", newline="") as file:
        writer = None
        for p in args.players:
            for row in timings(p, args.repeats):
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)


if __name__ == "__main__":
    main()
