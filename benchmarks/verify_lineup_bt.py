"""Replay exported team strengths through the pinned SendouQ fitter and probability function."""

import argparse
import csv
import json
import logging
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl
from rankings.analysis.transforms import bt_prob
from rankings.evaluation.loss import fit_alpha_parameter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=("pagerank", "teammate", "joint_bt", "lineup", "lineup_effects"),
    )
    args = parser.parse_args()
    logging.disable(logging.WARNING)
    methods = args.methods
    records = defaultdict(list)
    with (args.results / "forecasts.csv").open() as f:
        for row in csv.DictReader(f):
            records[row["dataset"]].append(row)
    reference = json.loads((args.results / "metrics.json").read_text())
    checks = {}
    for name, rows in records.items():
        checks[name] = {}
        cal = [r for r in rows if r["phase"] == "cal"]
        held = [r for r in rows if r["phase"] == "test"]
        winners = [2 * i if int(r["y"]) else 2 * i + 1 for i, r in enumerate(cal)]
        losers = [2 * i + 1 if int(r["y"]) else 2 * i for i, r in enumerate(cal)]
        games = pl.DataFrame({"winner_team_id": winners, "loser_team_id": losers})
        for method in methods:
            ratings = {
                2 * i + j: float(r[method + suffix])
                for i, r in enumerate(cal)
                for j, suffix in enumerate(("_a", "_b"))
            }
            alpha = fit_alpha_parameter(
                games,
                ratings,
                alpha_bounds=(0.1, 10.0),
                scheme="none",
                score_transform="bradley_terry",
                apply_threshold_filter=False,
            )
            diff = abs(alpha - reference[name][method]["alpha"])
            max_prob = 0.0
            clipped, proper, brier = [], [], []
            for r in held:
                a, b = float(r[method + "_a"]), float(r[method + "_b"])
                y = int(r["y"])
                p = bt_prob(a, b, alpha=alpha)
                max_prob = max(max_prob, abs(p - float(r[method + "_p"])))
                win = p if y else bt_prob(b, a, alpha=alpha)
                clipped.append(-math.log(min(1.0 - 1e-15, max(1e-15, win))))
                margin = alpha * (math.log(max(1e-12, a)) - math.log(max(1e-12, b)))
                proper.append(np.logaddexp(0.0, (1 - 2 * y) * margin))
                brier.append((p - y) ** 2)
            assert diff < 1e-6 and max_prob < 1e-6, (name, method, diff, max_prob)
            assert abs(np.mean(proper) - reference[name][method]["log_loss"]) < 1e-6
            assert abs(np.mean(brier) - reference[name][method]["brier"]) < 1e-6
            checks[name][method] = dict(
                alpha=alpha,
                alpha_error=diff,
                max_probability_error=max_prob,
                clipped_log_loss=float(np.mean(clipped)),
            )
    args.out.write_text(json.dumps(checks, indent=2) + "\n")
    print(
        "Validated",
        sum(map(len, checks.values())),
        "temperature fits and",
        sum(
            sum(r["phase"] == "test" for r in rows) * len(methods)
            for rows in records.values()
        ),
        "test probabilities.",
    )
    print(
        "Largest differences in alpha and probability",
        *(
            max(v[k] for m in checks.values() for v in m.values())
            for k in ("alpha_error", "max_probability_error")
        ),
    )
    first = "mixed" if "mixed" in checks else next(iter(checks))
    print(
        first, "clipped loss", *(checks[first][m]["clipped_log_loss"] for m in methods)
    )


if __name__ == "__main__":
    main()
