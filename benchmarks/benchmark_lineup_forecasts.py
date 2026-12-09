"""Evaluate lineup forecasts with a single calibrated BT slope and strictly earlier inputs."""

import argparse
import csv
import json
import logging
import math
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit

from benchmark_lineup_rankings import dense_lineup_fit, marginal_decay
from lineup_fixtures import (
    DAY,
    cricket_windows,
    delta_interval,
    fit_frames,
    previous_rosters,
    read_cricket,
    simulate_squads,
    synthetic_windows,
)
from loopr import LOOPREngine, bt_matchup_margin

METHODS = (
    "pagerank",
    "lineup_sum",
    "pagerank_neutral",
    "lineup_neutral",
    "player_contrast",
    "full_contrast",
    "team_record",
    "coin",
)
SYNTHETIC = ("mixed", "chemistry", "random", "weakest", "coin", "weaker_debuts")


def simulation(seed):
    regimes, abilities = simulate_squads(seed)
    shifted = abilities.copy()
    shifted[48:] -= 0.75
    rng = np.random.default_rng(seed + 4_000_000)
    regimes["weaker_debuts"] = [
        replace(
            m,
            y=int(
                rng.random()
                < expit(
                    (sum(shifted[i] for i in m.a) - sum(shifted[i] for i in m.b)) / 2
                )
            ),
        )
        for m in regimes["mixed"]
    ]
    return regimes


def team_records(history, real):
    wins, losses = Counter(), Counter()
    for game in history:
        a, b = (
            (game.left, game.right)
            if real
            else (tuple(sorted(game.a)), tuple(sorted(game.b)))
        )
        winner, loser = (a, b) if game.y else (b, a)
        wins[winner] += 1
        losses[loser] += 1
    return {
        team: (1 + wins[team]) / (1 + losses[team])
        for team in wins.keys() | losses.keys()
    }


def fitted_scores(matches, participants, apps, cutoff):
    engine = LOOPREngine(now_ts=cutoff)
    baseline = engine.rank_entities(matches, participants, appearances=apps)
    pagerank = dict(baseline.select("entity_id", "score").iter_rows())
    ids, resolved = engine.last_result.ids, engine._converted_matches_df
    vector, effects = dense_lineup_fit(resolved, ids)
    individual = {
        p: float(v)
        for p, v in zip(ids, vector * marginal_decay(resolved, ids, engine))
        if p in pagerank
    }
    last = defaultdict(lambda: -math.inf)
    for a, b, weight, ts in resolved.select(
        "winners", "losers", "weight", "ts"
    ).iter_rows():
        if weight > 0:
            for roster in (tuple(sorted(a)), tuple(sorted(b))):
                last[roster] = max(last[roster], ts)
    cfg = engine.config.engine
    for key in effects:
        age = max(0.0, (cutoff - last[key]) / DAY - cfg.score_decay_delay_days)
        effects[key] *= math.exp(-cfg.score_decay_rate * age)
    return pagerank, individual, effects


def side_inputs(side, scale, pagerank, individual, effects, record):
    base = sum(math.exp(pagerank[p]) for p in side if p in pagerank)
    fitted = sum(math.exp(individual[p]) for p in side if p in individual)
    missing = sum(p not in individual for p in side)
    player = scale * sum(individual.get(p, 0.0) for p in side) / len(side)
    return dict(
        pagerank=base,
        lineup_sum=fitted,
        pagerank_neutral=base + missing,
        lineup_neutral=fitted + missing,
        player_contrast=math.exp(player),
        full_contrast=math.exp(player + effects.get(tuple(sorted(side)), 0.0)),
        team_record=record,
        coin=1.0,
    )


def windows_to_rows(windows, dataset, seed, real, verify):
    rows = []
    largest_error = 0.0
    checked = 0
    for cutoff, fold, phase, history, targets in windows:
        assert max(g.ts for g in history) < cutoff <= min(g.ts for g in targets)
        assert {(g.event, g.mid) for g in history}.isdisjoint(
            (g.event, g.mid) for g in targets
        )
        matches, participants, apps = fit_frames(history)
        pagerank, individual, effects = fitted_scores(
            matches, participants, apps, cutoff
        )
        counts = Counter(apps["entity_id"].to_list())
        latest = previous_rosters(history) if real else {}
        form = team_records(history, real)
        if verify:
            actual = LOOPREngine(now_ts=cutoff)
            ranking = actual.rank_entities(
                matches, participants, appearances=apps, method="lineup"
            )
            observed = dict(ranking.select("entity_id", "score").iter_rows())
            assert observed.keys() == individual.keys()
            assert max(abs(observed[p] - individual[p]) for p in observed) < 1e-8
        for g in targets:
            a, b = (
                (latest.get(g.left, ()), latest.get(g.right, ()))
                if real
                else (g.a, g.b)
            )
            team_a, team_b = (
                (g.left, g.right) if real else (tuple(sorted(a)), tuple(sorted(b)))
            )
            row = dict(
                dataset=dataset,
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
                missing=int(not a or not b),
                all_rookie=int(
                    bool(a and b)
                    and (
                        all(counts[p] == 0 for p in a) or all(counts[p] == 0 for p in b)
                    )
                ),
                recurrent_sides=int(tuple(sorted(a)) in effects)
                + int(tuple(sorted(b)) in effects),
            )
            if a and b:
                scale = math.sqrt(2 * len(a) * len(b) / (len(a) + len(b)))
                left = side_inputs(
                    a, scale, pagerank, individual, effects, form.get(team_a, 1.0)
                )
                right = side_inputs(
                    b, scale, pagerank, individual, effects, form.get(team_b, 1.0)
                )
                if verify:
                    for method, scores in (
                        ("pagerank_neutral", pagerank),
                        ("lineup_neutral", observed),
                    ):
                        expected = math.log(left[method]) - math.log(right[method])
                        margin = bt_matchup_margin(scores, a, b)
                        largest_error = max(largest_error, abs(expected - margin))
                        assert abs(expected - margin) < 2e-8
                    checked += 1
            else:
                left, right = dict.fromkeys(METHODS, 1.0), dict.fromkeys(METHODS, 1.0)
                left["team_record"], right["team_record"] = (
                    form.get(team_a, 1.0),
                    form.get(team_b, 1.0),
                )
            for method in METHODS:
                row[method + "_a"], row[method + "_b"] = left[method], right[method]
            rows.append(row)
    return rows, dict(
        windows=len({r["cutoff"] for r in rows}),
        checked=checked,
        max_error=largest_error,
    )


def losses(rows, method):
    margin = np.array(
        [
            math.log(max(1e-12, r[method + "_a"]))
            - math.log(max(1e-12, r[method + "_b"]))
            for r in rows
        ]
    )
    return margin, np.array([r["y"] for r in rows])


def summarize(rows, real, methods=METHODS, pairs=None):
    cal = [r for r in rows if r["phase"] == "cal"]
    test = [r for r in rows if r["phase"] == "test"]
    assert max(r["cutoff"] for r in cal) < min(r["cutoff"] for r in test)
    assert len(rows) == len({(r["seed"], r["cutoff"], r["match"]) for r in rows})
    masks = {
        "overall": np.ones(len(test), dtype=bool),
        "known": np.array([r["unseen"] == 0 and not r["missing"] for r in test]),
        "any_unseen": np.array([r["unseen"] > 0 and not r["missing"] for r in test]),
        "all_rookie": np.array([bool(r["all_rookie"]) for r in test]),
        "sparse": np.array([r["sparse"] > 0 for r in test]),
    }
    out = {
        "cal": len(cal),
        "test": len(test),
        "coverage": {k: int(m.sum()) for k, m in masks.items()},
        **{
            k: sum(r[k] for r in test) for k in ("slots", "unseen", "sparse", "missing")
        },
    }
    reference = {}
    for method in methods:
        margin, y = losses(cal, method)

        def objective(alpha):
            return -np.log(
                np.clip(expit(alpha * (2 * y - 1) * margin), 1e-15, 1 - 1e-15)
            ).sum()

        alpha = (
            1.0
            if method == "coin"
            else float(
                minimize_scalar(objective, bounds=(0.1, 10.0), method="bounded").x
            )
        )
        margin, y = losses(test, method)
        z = alpha * margin
        prob = expit(z)
        vals = {
            "log_loss": np.logaddexp(0.0, (1 - 2 * y) * z),
            "brier": (prob - y) ** 2,
            "clipped_log_loss": -np.log(
                np.clip(expit((2 * y - 1) * z), 1e-15, 1 - 1e-15)
            ),
        }
        for r, p in zip(test, prob):
            r[method + "_p"] = float(p)
        out[method] = {
            "alpha": alpha,
            **{k: float(v.mean()) for k, v in vals.items()},
            "subgroups": {
                g: {k: float(v[mask].mean()) for k, v in vals.items()}
                for g, mask in masks.items()
                if g != "overall" and mask.any()
            },
        }
        reference[method] = vals
    units = np.asarray([r["cutoff"] if real else r["seed"] for r in test])
    out["paired"] = {}
    if pairs is None:
        pairs = {
            baseline: ("full_contrast", baseline)
            for baseline in (
                "pagerank",
                "lineup_sum",
                "lineup_neutral",
                "player_contrast",
                "team_record",
                "coin",
            )
        }
    for label, (candidate, baseline) in pairs.items():
        out["paired"][label] = {}
        for subgroup, mask in masks.items():
            if mask.any():
                out["paired"][label][subgroup] = {
                    k: delta_interval(
                        (reference[candidate][k] - reference[baseline][k])[mask],
                        units[mask],
                    )
                    for k in ("log_loss", "brier")
                }
    return out


def combined(datasets, metrics, real):
    # Each dataset has equal weight. The two simulations share both schedules and seed draws.
    result = {}
    for baseline in ("lineup_neutral", "lineup_sum", "pagerank", "team_record", "coin"):
        result[baseline] = {}
        for key in ("log_loss", "brier"):
            for group in ("overall",) if real else ("overall", "known"):
                rng = np.random.default_rng(20261209)
                averages, samples = [], []
                for name, rows in datasets.items():
                    held = [
                        r
                        for r in rows
                        if r["phase"] == "test"
                        and (
                            group == "overall"
                            or (r["unseen"] == 0 and not r["missing"])
                        )
                    ]
                    pred = []
                    for method in ("full_contrast", baseline):
                        margin, y = losses(held, method)
                        z = margin * metrics[name][method]["alpha"]
                        pred.append(
                            np.logaddexp(0.0, (1 - 2 * y) * z)
                            if key == "log_loss"
                            else (expit(z) - y) ** 2
                        )
                    difference = pred[0] - pred[1]
                    groups = np.asarray(
                        [r["cutoff"] if real else r["seed"] for r in held]
                    )
                    blocks = np.asarray(
                        [
                            (
                                difference[groups == u].sum(),
                                np.count_nonzero(groups == u),
                            )
                            for u in np.unique(groups)
                        ]
                    )
                    sample_rng = rng if real else np.random.default_rng(20261209)
                    draws = blocks[
                        sample_rng.integers(len(blocks), size=(5000, len(blocks)))
                    ].sum(axis=1)
                    averages.append(float(difference.mean()))
                    samples.append(draws[:, 0] / draws[:, 1])
                result[baseline][key + "_" + group] = dict(
                    delta=float(np.mean(averages)),
                    ci=np.quantile(np.mean(samples, axis=0), [0.025, 0.975]).tolist(),
                )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("dev", "reserved"), required=True)
    parser.add_argument("--bbl", type=Path)
    parser.add_argument("--wbb", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--verify-api", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    logging.disable(logging.WARNING)
    datasets = defaultdict(list)
    diagnostics = defaultdict(list)
    for seed in range(6201, 6204) if args.phase == "dev" else range(6501, 6513):
        for name, games in simulation(seed).items():
            rows, check = windows_to_rows(
                synthetic_windows(games), name, seed, False, args.verify_api
            )
            datasets[name].extend(rows)
            diagnostics[name].append(check)
        print("Finished simulation seed", seed, flush=True)
    omissions = {}
    for name, archive in (("BBL", args.bbl), ("WBBL", args.wbb)):
        if archive:
            games, skipped = read_cricket(
                archive, date(2018, 7, 1), date(2025, 7, 1), season_start_month=7
            )
            cuts = cricket_windows(games, date(2021, 7, 1), date(2023, 7, 1))
            rows, check = windows_to_rows(cuts, name, -1, True, args.verify_api)
            datasets[name] = rows
            diagnostics[name].append(check)
            omissions[name] = {"included": len(games), "skipped": skipped}
    metrics = {
        name: summarize(rows, name not in SYNTHETIC) for name, rows in datasets.items()
    }
    summary = {
        "primary": combined(
            {k: datasets[k] for k in ("mixed", "chemistry")}, metrics, False
        ),
        "verification": diagnostics,
        "samples": omissions,
    }
    real = {k: v for k, v in datasets.items() if k not in SYNTHETIC}
    if real:
        summary["real"] = combined(real, metrics, True)
    for name, stats in metrics.items():
        print(name, {m: round(stats[m]["log_loss"], 4) for m in METHODS}, flush=True)
    for filename, obj in (("metrics", metrics), ("summary", summary)):
        (args.out / (filename + ".json")).write_text(json.dumps(obj, indent=2) + "\n")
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
