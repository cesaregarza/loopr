"""Confirm opt-in BT cold-start inputs with arrivals in both calibration and test."""

import argparse
import csv
import json
import logging
import math
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from benchmark_lineup_forecasts import losses, summarize
from lineup_fixtures import (
    DAY,
    START,
    Match,
    cricket_windows,
    delta_interval,
    fit_frames,
    previous_rosters,
    read_cricket,
    synthetic_windows,
)
from loopr import bt_matchup_margin, rank_entities

METHODS = ("pagerank", "pagerank_neutral", "lineup_sum", "lineup_neutral", "coin")
PAIRS = {
    "lineup": ("lineup_neutral", "lineup_sum"),
    "pagerank": ("pagerank_neutral", "pagerank"),
    "lineup_against_coin": ("lineup_neutral", "coin"),
}


def arrival_schedules(seed):
    ability_rng, schedule, outcomes = (
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)
    )
    ability = ability_rng.standard_normal(72)
    variants = {
        "rookies_average": 0.0,
        "rookies_weaker": -0.75,
        "rookies_stronger": 0.75,
    }
    result = {name: [] for name in variants}
    for mid in range(960):
        day = mid // 8
        n = 32 + 8 * (day // 20)
        if schedule.random() < 0.65:
            groups = schedule.choice(n // 4, 2, replace=False)
            players = [4 * int(g) + j for g in groups for j in range(4)]
        else:
            players = list(map(int, schedule.choice(n, 8, replace=False)))
        a, b = tuple(players[:4]), tuple(players[4:])
        initial = sum(ability[i] for i in a) - sum(ability[i] for i in b)
        entrants = sum(i >= 32 for i in a) - sum(i >= 32 for i in b)
        u = outcomes.random()
        for name, shift in variants.items():
            y = int(u < expit((initial + shift * entrants) / 2))
            result[name].append(Match(START + day * DAY, day // 10, mid, 1, 2, a, b, y))
    return result


def mask_rosters(a, b, mid):
    rng = np.random.default_rng([20261210, mid])
    if rng.random() < 0.1:
        pick = int(rng.integers(2))
        return tuple(
            tuple(-(p + 1) for p in side) if i == pick else side
            for i, side in enumerate((a, b))
        )
    return tuple(
        tuple(-(p + 1) if rng.random() < 0.15 else p for p in side) for side in (a, b)
    )


def evaluate(windows, dataset, seed, real=False):
    datasets = defaultdict(list)
    checks = {
        "fits": 0,
        "matchup_queries": 0,
        "max_known_margin_error": 0.0,
        "max_reference_error": 0.0,
    }
    for cutoff, fold, phase, history, targets in windows:
        assert max(g.ts for g in history) < cutoff <= min(g.ts for g in targets)
        assert {(g.event, g.mid) for g in history}.isdisjoint(
            (g.event, g.mid) for g in targets
        )
        matches, players, apps = fit_frames(history)
        counts = Counter(apps["entity_id"].to_list())
        ratings = {}
        for method in ("pagerank", "lineup"):
            frame = rank_entities(
                matches, players, appearances=apps, now_ts=cutoff, method=method
            )
            ratings[method] = dict(frame.select("entity_id", "score").iter_rows())
        assert ratings["pagerank"].keys() == ratings["lineup"].keys()
        latest = previous_rosters(history) if real else {}
        checks["fits"] += 1
        for g in targets:
            left, right = (
                (latest.get(g.left, ()), latest.get(g.right, ()))
                if real
                else (g.a, g.b)
            )
            scenarios = {dataset: (left, right)}
            if real:
                scenarios[dataset + "_masked"] = mask_rosters(left, right, g.mid)
            for label, (a, b) in scenarios.items():
                available = bool(a and b)
                row = dict(
                    dataset=label,
                    seed=seed,
                    phase=phase,
                    fold=fold,
                    cutoff=cutoff,
                    match=g.mid,
                    y=g.y,
                    history=len(history),
                    slots=len(a) + len(b),
                    unseen=sum(counts[p] == 0 for p in (*a, *b)),
                    sparse=sum(0 < counts[p] < 5 for p in (*a, *b)),
                    missing=int(not available),
                    all_rookie=int(
                        available
                        and (
                            all(counts[p] == 0 for p in a)
                            or all(counts[p] == 0 for p in b)
                        )
                    ),
                    coin_a=1.0,
                    coin_b=1.0,
                )
                for method, scores in ratings.items():
                    skip = "lineup_sum" if method == "lineup" else method
                    corrected = method + "_neutral"
                    if available:
                        left_sum = sum(math.exp(scores[p]) for p in a if p in scores)
                        right_sum = sum(math.exp(scores[p]) for p in b if p in scores)
                        pred = bt_matchup_margin(scores, a, b)
                        direct = math.log(
                            max(1e-12, sum(math.exp(scores.get(p, 0.0)) for p in a))
                        ) - math.log(
                            max(1e-12, sum(math.exp(scores.get(p, 0.0)) for p in b))
                        )
                        checks["max_reference_error"] = max(
                            checks["max_reference_error"], abs(direct - pred)
                        )
                        if all(p in scores for p in (*a, *b)):
                            native = math.log(max(1e-12, left_sum)) - math.log(
                                max(1e-12, right_sum)
                            )
                            checks["max_known_margin_error"] = max(
                                checks["max_known_margin_error"], abs(native - pred)
                            )
                        checks["matchup_queries"] += 1
                    else:
                        left_sum = right_sum = 1.0
                        pred = 0.0
                    row[skip + "_a"], row[skip + "_b"] = left_sum, right_sum
                    row[corrected + "_a"], row[corrected + "_b"] = (
                        math.exp(pred / 2),
                        math.exp(-pred / 2),
                    )
                datasets[label].append(row)
    assert (
        checks["max_known_margin_error"] < 1e-12
        and checks["max_reference_error"] < 1e-12
    )
    return datasets, checks


def calibration_sensitivity(rows, original, real):
    """Secondary check using the convex uncapped calibration loss on earlier games."""
    cal = [r for r in rows if r["phase"] == "cal"]
    held = [r for r in rows if r["phase"] == "test"]
    groups = [r["cutoff"] if real else r["seed"] for r in held]
    result, forecast_losses = {}, {}
    for method in METHODS[:-1]:
        margin, y = losses(cal, method)
        signed = (2 * y - 1) * margin

        def gradient(slope):
            return -np.mean(signed * expit(-slope * signed))

        if gradient(0.1) >= 0:
            slope = 0.1
        elif gradient(10.0) <= 0:
            slope = 10.0
        else:
            slope = brentq(gradient, 0.1, 10.0)

        def clipped_cal(s):
            return float(-np.log(np.clip(expit(s * signed), 1e-15, 1.0 - 1e-15)).mean())

        margin, y = losses(held, method)
        z = slope * margin
        loss = np.logaddexp(0.0, (1 - 2 * y) * z)
        brier = (expit(z) - y) ** 2
        forecast_losses[method] = (loss, brier)
        result[method] = dict(
            alpha=float(slope),
            log_loss=float(loss.mean()),
            brier=float(brier.mean()),
            clipped_cal_native=clipped_cal(original[method]["alpha"]),
            clipped_cal_at_uncapped_fit=clipped_cal(slope),
        )
    for family, native in (("lineup", "lineup_sum"), ("pagerank", "pagerank")):
        result[family + "_paired"] = {
            metric: delta_interval(a - b, groups)
            for metric, a, b in zip(
                ("log_loss", "brier"),
                forecast_losses[family + "_neutral"],
                forecast_losses[native],
            )
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpl", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    logging.disable(logging.WARNING)
    datasets = defaultdict(list)
    diagnostics = defaultdict(list)
    for seed in range(7101, 7113):
        for name, games in arrival_schedules(seed).items():
            results, checks = evaluate(synthetic_windows(games), name, seed)
            datasets[name].extend(results[name])
            diagnostics[name].append(checks)
        print("Confirmed arrival schedule", seed, flush=True)
    sample = {}
    if args.cpl:
        games, skipped = read_cricket(args.cpl, date(2018, 1, 1), date(2026, 1, 1))
        results, checks = evaluate(
            cricket_windows(games, date(2021, 1, 1), date(2023, 1, 1)),
            "CPL",
            -1,
            real=True,
        )
        datasets.update(results)
        diagnostics["CPL"].append(checks)
        sample = {"included": len(games), "omitted": skipped}
    metrics = {
        name: summarize(rows, name.startswith("CPL"), methods=METHODS, pairs=PAIRS)
        for name, rows in datasets.items()
    }
    sensitivity = {
        name: calibration_sensitivity(rows, metrics[name], name.startswith("CPL"))
        for name, rows in datasets.items()
    }
    (args.out / "calibration-sensitivity.json").write_text(
        json.dumps(sensitivity, indent=2) + "\n"
    )
    for name, stats in metrics.items():
        print(name, {m: round(stats[m]["log_loss"], 5) for m in METHODS}, flush=True)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (args.out / "checks.json").write_text(
        json.dumps({"checks": diagnostics, "CPL": sample}, indent=2) + "\n"
    )
    with (args.out / "forecasts.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                *next(iter(datasets.values()))[0],
                *(m + "_p" for m in METHODS),
            ],
        )
        writer.writeheader()
        for rows in datasets.values():
            writer.writerows(rows)


if __name__ == "__main__":
    main()
