"""Time exact match effects for one or more players, checking both paths agree.

From a LOOPR checkout: PYTHONPATH=src python benchmarks/benchmark_shared_match.py
"""
from argparse import ArgumentParser
import json
from statistics import median
from time import perf_counter

from benchmark_loo_refits import Case, fit, schedule


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--players", type=int, default=512)
    parser.add_argument("--matches", type=int, default=1280)
    parser.add_argument("--seed", type=int, default=509)
    args = parser.parse_args()
    case = Case("rotating", args.players, 4, args.matches)
    games = schedule(case, args.seed)
    engine = fit(case, games)
    engine.prepare_loo_analyzer()
    sample_size = min(32, case.matches)
    for width in (1, 2, 4, 8):
        jobs = [
            (mid, list(games.winners[mid]) + list(games.losers[mid]))
            for mid in range(sample_size)
        ]
        times = {"scalar": [], "batch": []}
        for repeat in range(6):
            outputs = {}
            for method in (list(times) if repeat % 2 else list(reversed(times))):
                start = perf_counter()
                if method == "batch":
                    outputs[method] = [
                        engine.analyze_match_impacts(mid, people[:width], event_id=mid)
                        for mid, people in jobs
                    ]
                else:
                    outputs[method] = [
                        [engine.analyze_match_impact(mid, person, event_id=mid) for person in people[:width]]
                        for mid, people in jobs
                    ]
                elapsed = perf_counter() - start
                if repeat:
                    times[method].append(elapsed)
            assert outputs["scalar"] == outputs["batch"]
        print(json.dumps({
            "players_per_query": width, "matches_queried": sample_size,
            "scalar_ms": 1000 * median(times["scalar"]),
            "batch_ms": 1000 * median(times["batch"]),
            "speedup": median(times["scalar"]) / median(times["batch"]),
        }))


if __name__ == "__main__":
    main()
