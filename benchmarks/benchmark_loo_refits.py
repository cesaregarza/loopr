"""Check single-match impacts against fresh PageRank solves on seeded schedules.

Run from a checkout with PYTHONPATH=src. --output keeps every query, including
its independent oracle, method, and timing. Use the same script on each revision.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl
from scipy.sparse import coo_matrix

from loopr import ExposureLogOddsConfig, LOOPREngine
from loopr.core import EngineConfig, PageRankConfig

NOW = 1_700_000_000
ALPHA = 0.85
SMOOTHING = 0.02


@dataclass(frozen=True)
class Case:
    name: str
    players: int
    team: int
    matches: int


CASES = (
    Case("rotating", 96, 4, 256),
    Case("one-sided", 96, 4, 256),
    Case("one-bridge", 96, 4, 256),
    Case("wide-teams", 512, 8, 1280),
)


@dataclass
class Schedule:
    winners: np.ndarray
    losers: np.ndarray
    age_days: np.ndarray


def schedule(case: Case, seed: int) -> Schedule:
    rng = np.random.default_rng(seed)
    pools = [np.arange(case.players)]
    if case.name == "one-bridge":
        pools = np.array_split(pools[0], 2)
    width = 2 * case.team
    games = []
    # Two complete rounds per pool: every query can remove one match without
    # eliminating a player's entire measured exposure.
    for pool in pools:
        for _ in range(2):
            games.extend(rng.permutation(pool).reshape(-1, width))
    for i in range(case.matches - len(games)):
        games.append(rng.choice(pools[i % len(pools)], width, replace=False))
    games = np.array(games)
    if case.name == "one-sided":
        # Lowest IDs always win, highest IDs always lose, middle players mix.
        games.sort(axis=1)
    if case.name == "one-bridge":
        games[-1] = np.concatenate([rng.choice(p, case.team, replace=False) for p in pools])
    return Schedule(games[:, :case.team], games[:, case.team:], rng.integers(0, 30, len(games)))


def fit(case: Case, games: Schedule) -> LOOPREngine:
    mids = np.arange(case.matches)
    matches = pl.DataFrame({
        "event_id": mids, "match_id": mids,
        "winner_id": np.zeros(case.matches, dtype=int),
        "loser_id": np.ones(case.matches, dtype=int),
        "completed_at": NOW - 86400 * games.age_days,
    })
    participants = pl.DataFrame({
        "event_id": np.repeat(mids, 2 * case.team),
        "group_id": np.tile(np.repeat([0, 1], case.team), case.matches),
        "entity_id": np.column_stack([games.winners, games.losers]).ravel(),
    })
    config = ExposureLogOddsConfig(
        engine=EngineConfig(score_decay_rate=0), use_tick_tock_active=False,
        fixed_lambda=SMOOTHING, pagerank=PageRankConfig(alpha=ALPHA, tol=1e-13, max_iter=1000),
    )
    engine = LOOPREngine(config=config, now_ts=NOW)
    engine.rank_entities(matches, participants, component_policy="allow")
    return engine


def refit(case: Case, games: Schedule, omit=None):
    """Rebuild raw edges from the retained games, then independently iterate to convergence."""
    mask = np.arange(case.matches) != omit if omit is not None else np.ones(case.matches, bool)
    winners, losers = games.winners[mask], games.losers[mask]
    share = 2.0 ** (-games.age_days[mask] / 30.0) / case.team**2
    rho = np.full(case.players, 1e-12)
    for side in (winners, losers):
        np.add.at(rho, side, share[:, None])
    rho /= rho.sum()
    rows = winners.repeat(case.team, axis=1).ravel()
    cols = np.tile(losers, (1, case.team)).ravel()
    raw = coo_matrix((share.repeat(case.team**2), (rows, cols)), shape=(case.players, case.players)).tocsr()

    def solve(matrix):
        totals = np.asarray(matrix.sum(axis=0)).ravel()
        inverse = np.divide(1.0, totals, out=np.zeros_like(totals), where=totals > 0)
        transition = matrix.multiply(inverse).tocsr()
        dangling = totals == 0
        x = rho.copy()
        for _ in range(1000):
            updated = ALPHA * (transition @ x + x[dangling].sum() * rho) + (1 - ALPHA) * rho
            if np.linalg.norm(updated - x, 1) < 1e-14:
                return updated
            x = updated
        raise RuntimeError("independent refit did not converge")

    win, loss = solve(raw), solve(raw.transpose())
    scores = np.log((win + SMOOTHING * rho) / (loss + SMOOTHING * rho))
    return scores, win, loss


def queries(case: Case, games: Schedule, seed: int):
    rng = np.random.default_rng(1000 + seed)
    slots = np.column_stack([games.winners, games.losers])
    counts = np.bincount(slots.ravel(), minlength=case.players)
    if case.name == "one-bridge":
        focal = sorted(slots[-1], key=lambda p: (-counts[p], p))[0]
    else:
        focal = int(np.argmax(counts))
    candidates = np.flatnonzero((slots == focal).any(axis=1))
    sample = rng.choice(candidates, min(12, len(candidates)), replace=False)
    if case.name == "one-bridge" and case.matches - 1 not in sample:
        sample[0] = case.matches - 1
    for mid in sorted(sample):
        others = np.setdiff1d(np.arange(case.players), slots[mid])
        yield int(mid), int(focal), int(rng.choice(others))


def benchmark(case: Case, seed: int, variants, repeats):
    games = schedule(case, seed)
    engine = fit(case, games)
    before, _, _ = refit(case, games)
    np.testing.assert_allclose(
        engine.last_result.scores, before[engine.last_result.ids], atol=1e-10, rtol=0
    )
    started = perf_counter()
    engine.prepare_loo_analyzer()
    prep_ms = (perf_counter() - started) * 1000
    analyzer = engine.get_loo_analyzer()
    records = []
    for mid, focal, remote in queries(case, games, seed):
        started = perf_counter()
        after, win, loss = refit(case, games, mid)
        refit_ms = (perf_counter() - started) * 1000
        for entity, role in ((focal, "participant"), (remote, "nonparticipant")):
            records.append(dict(case=case.name, seed=seed, match=mid, entity=entity,
                                role=role, truth=after[entity] - before[entity],
                                ref_win=win[entity], ref_loss=loss[entity],
                                prep_ms=prep_ms, refit_ms=refit_ms))
    # Warm the selected paths; time the public exact query and analyzer variants
    # with identical requests and a rotating method order.
    def query(variant, record):
        if variant == "adaptive":
            return engine.analyze_match_impact(record["match"], record["entity"], score_tolerance=0.001)
        if variant == "exact":
            return engine.analyze_match_impact(record["match"], record["entity"])
        return analyzer.impact_of_match_on_entity_variant(record["match"], record["entity"], variant=variant)

    first_query_us = {}
    for name in variants:
        started = perf_counter()
        query(name, records[0])
        first_query_us[name] = (perf_counter() - started) * 1e6
    for record in records:
        results = {}
        for rep in range(repeats):
            rotate = (rep + record["match"]) % len(variants)
            for name in variants[rotate:] + variants[:rotate]:
                started = perf_counter()
                impact = query(name, record)
                elapsed_us = (perf_counter() - started) * 1e6
                assert impact["ok"]
                internals = impact["internals"]
                win_bound = internals.get("win_pr_l1_bound")
                loss_bound = internals.get("loss_pr_l1_bound")
                if win_bound is not None:
                    assert abs(impact["new"]["s_win"] - record["ref_win"]) <= win_bound + 1e-12
                    assert abs(impact["new"]["s_loss"] - record["ref_loss"]) <= loss_bound + 1e-12
                score_bound = internals.get("score_error_bound")
                if score_bound is not None:
                    assert abs(impact["delta"]["score"] - record["truth"]) <= score_bound + 1e-10
                row = results.setdefault(name, dict(
                    **record, variant=name, delta=impact["delta"]["score"],
                    win=impact["new"]["s_win"], loss=impact["new"]["s_loss"],
                    win_pr_l1_bound=win_bound, loss_pr_l1_bound=loss_bound,
                    first_query_us=first_query_us[name], score_error_bound=score_bound, win_steps=internals.get("win_steps"),
                    loss_steps=internals.get("loss_steps"), win_exact=internals.get("win_exact"),
                    loss_exact=internals.get("loss_exact"), times=[]))
                row["times"].append(elapsed_us)
        for row in results.values():
            row["median_us"] = float(np.median(row.pop("times")))
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 37, 71])
    parser.add_argument("--cases", nargs="+", choices=[c.name for c in CASES])
    parser.add_argument("--variants", nargs="+", default=["exact", "perturb_2", "perturb_4"])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    writer = None
    with args.output.open("w", newline="") as file:
        for case in CASES:
            if args.cases and case.name not in args.cases:
                continue
            for seed in args.seeds:
                for row in benchmark(case, seed, args.variants, args.repeats):
                    if writer is None:
                        writer = csv.DictWriter(file, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)


if __name__ == "__main__":
    main()
