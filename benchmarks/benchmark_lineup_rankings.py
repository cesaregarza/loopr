"""Benchmark individual skill recovery and the one-parameter team BT forecast.

Run from the repository with PYTHONPATH=src and one BLAS/Polars thread.
Use --ipl-zip with the licensed Cricsheet IPL JSON archive to include real games.
"""

import argparse
import csv
import json
import logging
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import solve
from scipy.optimize import minimize, minimize_scalar
from scipy.sparse import csr_matrix, hstack
from scipy.special import expit

from lineup_fixtures import (
    DAY,
    delta_interval,
    fit_frames,
    ipl_windows,
    previous_rosters,
    read_ipl,
    simulate_squads,
    skill_metrics,
    synthetic_windows,
)
from loopr import LOOPREngine, rank_entities
from loopr.algorithms._lineup import lineup_design, solve_lineup_ridge

METHODS = ("pagerank", "teammate", "joint_bt", "lineup", "lineup_effects")


def add_lineup_effects(design, mdf):
    sides = [
        (tuple(sorted(a)), tuple(sorted(b)))
        for a, b in mdf.select("winners", "losers").iter_rows()
    ]
    counts = Counter(
        side
        for row, weight in zip(sides, mdf["weight"])
        if weight > 0
        for side in set(row)
        if len(side) > 1
    )
    ids = {
        side: i
        for i, side in enumerate(sorted(s for s, count in counts.items() if count >= 2))
    }
    rows, columns, signs = [], [], []
    for row, (a, b) in enumerate(sides):
        for side, sign in ((a, 1.0), (b, -1.0)):
            if side in ids:
                rows.append(row)
                columns.append(ids[side])
                signs.append(sign)
    extras = csr_matrix((signs, (rows, columns)), shape=(len(sides), len(ids)))
    return hstack((design, extras), format="csr")


def dense_lineup_fit(matches, player_ids):
    """Build and solve the normal equations independently for small benchmark inputs."""
    positions = {player: i for i, player in enumerate(player_ids)}
    games = list(matches.select("winners", "losers", "weight").iter_rows())
    appearances = Counter()
    for winners, losers, weight in games:
        if weight > 0:
            for side in {frozenset(winners), frozenset(losers)}:
                if len(side) > 1:
                    appearances[side] += 1
    repeated = [side for side, count in appearances.items() if count >= 2]
    squad_index = {side: len(positions) + j for j, side in enumerate(repeated)}
    X = np.zeros((len(games), len(positions) + len(squad_index)))
    for row, (winners, losers, _) in enumerate(games):
        scale = np.sqrt(2 * len(winners) * len(losers) / (len(winners) + len(losers)))
        for sign, members in ((1, winners), (-1, losers)):
            for player in members:
                X[row, positions[player]] += sign * scale / len(members)
            col = squad_index.get(frozenset(members))
            if col is not None:
                X[row, col] += sign
    weights = np.array([game[2] for game in games])
    system = np.eye(X.shape[1]) + X.T @ (weights[:, None] * X) / 4
    coefficients = solve(system, X.T @ weights / 2, assume_a="pos")
    effects = {tuple(sorted(side)): coefficients[i] for side, i in squad_index.items()}
    return coefficients[: len(positions)], effects


def solve_joint_bt(design, weights):
    def objective(theta):
        margin = design @ theta
        loss = weights @ np.logaddexp(0.0, -margin) + 0.5 * (theta @ theta)
        return loss, theta - design.T @ (weights * expit(-margin))

    result = minimize(
        objective,
        np.zeros(design.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 500, "ftol": 1e-13, "gtol": 1e-8},
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def marginal_decay(mdf, ids, engine):
    last = defaultdict(float)
    for a, b, ts in mdf.select("winners", "losers", "ts").iter_rows():
        for i in (*a, *b):
            last[i] = max(last[i], ts)
    cfg = engine.config.engine
    age = (engine.clock.now - np.array([last[i] for i in ids])) / DAY
    return np.exp(
        -max(cfg.score_decay_rate, 0.0)
        * np.maximum(0.0, age - cfg.score_decay_delay_days)
    )


def evaluate_windows(windows, name, seed, abilities, games, fits, verify):
    for cutoff, fold, phase, history, targets in windows:
        assert max(m.ts for m in history) < cutoff <= min(m.ts for m in targets)
        assert {(m.event, m.mid) for m in history}.isdisjoint(
            (m.event, m.mid) for m in targets
        )
        train, participants, apps = fit_frames(history)
        starts = perf_counter()
        engine = LOOPREngine(now_ts=cutoff)
        base = engine.rank_entities(
            train, participants, appearances=apps, include_teammate_score=True
        )
        base_ms = 1000 * (perf_counter() - starts)
        fitted, mdf = engine.last_result, engine._converted_matches_df
        ids = fitted.ids
        scores = {
            "pagerank": dict(base.select("entity_id", "score").iter_rows()),
            "teammate": dict(
                base.select("entity_id", "teammate_log_score").iter_rows()
            ),
        }
        times = {
            "pagerank": 1000 * engine.last_stage_timings["pagerank"],
            "teammate": 1000 * engine.last_stage_timings["teammate_adjustment"],
        }
        t0 = perf_counter()
        design = lineup_design(mdf, ids)
        weights = mdf["weight"].to_numpy()
        decay = marginal_decay(mdf, ids, engine)
        design_ms = 1000 * (perf_counter() - t0)
        for method in METHODS[2:]:
            t0 = perf_counter()
            if method == "joint_bt":
                vector = solve_joint_bt(design, weights)
            elif method == "lineup_effects":
                vector = solve_lineup_ridge(add_lineup_effects(design, mdf), weights)[
                    : len(ids)
                ]
            else:
                vector = solve_lineup_ridge(design, weights)
            vector *= decay
            times[method] = design_ms + 1000 * (perf_counter() - t0)
            scores[method] = {
                i: float(v) for i, v in zip(ids, vector) if i in scores["pagerank"]
            }
        package_ms = max_error = dense_error = None
        if verify:
            t0 = perf_counter()
            actual = rank_entities(
                train, participants, appearances=apps, now_ts=cutoff, method="lineup"
            )
            package_ms = 1000 * (perf_counter() - t0)
            data = dict(actual.select("entity_id", "score").iter_rows())
            assert set(data) == set(scores[verify])
            max_error = max(abs(v - scores[verify][i]) for i, v in data.items())
            assert max_error < 1e-8
            expected = dict(zip(ids, dense_lineup_fit(mdf, ids)[0] * decay))
            dense_error = max(
                abs(score - expected[player]) for player, score in data.items()
            )
            assert dense_error < 1e-8
            scores[verify] = data
        for method in METHODS:
            rho, within = (
                skill_metrics(scores[method], abilities)
                if abilities is not None
                else (None, None)
            )
            fits.append(
                dict(
                    dataset=name,
                    seed=seed,
                    cutoff=cutoff,
                    fold=fold,
                    phase=phase,
                    method=method,
                    history=len(history),
                    players=len(scores[method]),
                    rho=rho,
                    within=within,
                    solver_ms=times[method],
                    graph_with_teammate_ms=base_ms,
                    public_lineup_ms=package_ms if method == verify else None,
                    max_score_error=max_error if method == verify else None,
                    dense_score_error=dense_error if method == verify else None,
                )
            )
        counts = Counter(apps["entity_id"].to_list())
        roster_history = previous_rosters(history) if abilities is None else {}
        for game in targets:
            # The real target game's players are held out along with its outcome.
            if abilities is None:
                a, b = (
                    roster_history.get(game.left, ()),
                    roster_history.get(game.right, ()),
                )
            else:
                a, b = game.a, game.b
            roster = (*a, *b)
            missing_side = not a or not b
            row = dict(
                dataset=name,
                seed=seed,
                phase=phase,
                fold=fold,
                cutoff=cutoff,
                match=game.mid,
                y=game.y,
                slots=len(roster),
                sparse=sum(0 < counts[i] < 5 for i in roster),
                unseen=sum(counts[i] == 0 for i in roster),
                missing_side=int(missing_side),
                unranked=sum(i not in scores["pagerank"] for i in roster),
            )
            for method in METHODS:
                mapping = scores[method]
                sa = (
                    sum(np.exp(mapping[p]) for p in a if p in mapping)
                    if not missing_side
                    else 1.0
                )
                sb = (
                    sum(np.exp(mapping[p]) for p in b if p in mapping)
                    if not missing_side
                    else 1.0
                )
                row[method + "_a"], row[method + "_b"] = sa, sb
            games.append(row)


def summarize(games, fits, real):
    cal = [r for r in games if r["phase"] == "cal"]
    held = [r for r in games if r["phase"] == "test"]
    assert len({(r["seed"], r["fold"], r["match"]) for r in games}) == len(games)
    assert max(r["cutoff"] for r in cal) < min(r["cutoff"] for r in held)
    known = np.array([r["unranked"] == 0 and not r["missing_side"] for r in held])
    out = dict(
        cal=len(cal),
        test=len(held),
        fully_known=int(known.sum()),
        missing_sides=sum(r["missing_side"] for r in held),
        slots=sum(r["slots"] for r in held),
        unseen=sum(r["unseen"] for r in held),
        sparse=sum(r["sparse"] for r in held),
        unranked=sum(r["unranked"] for r in held),
    )
    clusters = [r["cutoff"] if real else r["seed"] for r in held]
    forecast_metrics = {"log_loss", "clipped_log_loss", "brier"}
    metric_data = {}
    for method in METHODS:

        def margins(rows):
            return np.array(
                [
                    np.log(max(1e-12, r[method + "_a"]))
                    - np.log(max(1e-12, r[method + "_b"]))
                    for r in rows
                ]
            )

        signs = np.array([2 * r["y"] - 1 for r in cal])
        signed = signs * margins(cal)

        def cal_loss(alpha):
            return -np.log(np.clip(expit(alpha * signed), 1e-15, 1.0 - 1e-15)).sum()

        alpha = float(minimize_scalar(cal_loss, bounds=(0.1, 10.0), method="bounded").x)
        z = alpha * margins(held)
        y = np.asarray([r["y"] for r in held])
        prob = expit(z)
        for r, p in zip(held, prob):
            r[method + "_p"] = float(p)
        fs = sorted(
            (r for r in fits if r["phase"] == "test" and r["method"] == method),
            key=lambda r: (r["seed"], r["cutoff"]),
        )
        metrics = dict(
            log_loss=np.logaddexp(0.0, (1 - 2 * y) * z),
            clipped_log_loss=-np.log(
                np.clip(expit((2 * y - 1) * z), 1e-15, 1.0 - 1e-15)
            ),
            brier=(prob - y) ** 2,
        )
        if not real:
            metrics.update(
                rho=np.array([r["rho"] for r in fs]),
                within=np.array([r["within"] for r in fs]),
            )
        metric_data[method] = metrics
        out[method] = dict(
            alpha=alpha,
            solver_ms=float(np.median([r["solver_ms"] for r in fs])),
            graph_with_teammate_ms=float(
                np.median([r["graph_with_teammate_ms"] for r in fs])
            ),
        )
        if fs[0]["public_lineup_ms"] is not None:
            out[method]["public_lineup_ms"] = float(
                np.median([r["public_lineup_ms"] for r in fs])
            )
        for metric, vals in metrics.items():
            out[method][metric] = float(vals.mean())
            if metric in forecast_metrics and np.any(known):
                out[method][metric + "_fully_known"] = float(vals[known].mean())
            for ref in ("pagerank", "teammate"):
                if ref not in metric_data or method == ref:
                    continue
                groups = (
                    clusters if metric in forecast_metrics else [r["seed"] for r in fs]
                )
                out[method][metric + "_vs_" + ref] = delta_interval(
                    vals - metric_data[ref][metric], groups
                )
    return out


def write_csv(path, rows):
    fields = list(dict.fromkeys([*rows[0], *rows[-1]]))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("dev", "reserved"), required=True)
    parser.add_argument("--ipl-zip", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--verify-api",
        choices=("lineup_effects",),
        help="Verify the public lineup method against a dense reference on every fit.",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    logging.disable(logging.WARNING)
    games, fits = defaultdict(list), defaultdict(list)
    for seed in range(2601, 2604) if args.phase == "dev" else range(2901, 2913):
        regimes, abilities = simulate_squads(seed)
        for name, rows in regimes.items():
            evaluate_windows(
                synthetic_windows(rows),
                name,
                seed,
                abilities,
                games[name],
                fits[name],
                args.verify_api,
            )
        print("Completed simulation seed", seed, flush=True)
    if args.ipl_zip:
        rows, omitted = read_ipl(args.ipl_zip)
        print("IPL outright games", len(rows), "omissions", omitted, flush=True)
        evaluate_windows(
            ipl_windows(rows),
            "IPL",
            -1,
            None,
            games["IPL"],
            fits["IPL"],
            args.verify_api,
        )
    stats = {}
    for name, rows in games.items():
        stats[name] = summarize(rows, fits[name], name == "IPL")
        print(
            name,
            {
                m: (
                    round(stats[name][m].get("rho", 0), 4),
                    round(stats[name][m]["log_loss"], 4),
                )
                for m in METHODS
            },
            flush=True,
        )
    write_csv(args.out / "forecasts.csv", [r for rows in games.values() for r in rows])
    write_csv(args.out / "fits.csv", [r for rows in fits.values() for r in rows])
    (args.out / "metrics.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
