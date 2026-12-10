"""Measure where an individual LOOPR leaderboard survives a split by tournament."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import rankdata

from loopr import ExposureLogOddsConfig, LOOPREngine, prepare_rank_inputs
from loopr.cli import _read_table
from loopr.core.preparation import prepare_weighted_matches, resolve_match_participants


# Set before examining results. Depth is measured from the top of the full leaderboard.
BANDS = {
    "events": (1, 2, 4, 8, 16, 32),
    "matches": (1, 5, 10, 25, 50, 100),
    "opponents": (1, 10, 25, 50, 100, 200),
    "depth_pct": (0, 5, 25, 50, 75),
}
KEY = ["event_id", "match_id"]


def snapshot(matches, participants, appearances, cutoff):
    """Filter the three tables before computing any scores or support counts."""
    time_cols = [
        pl.col(k).cast(pl.Float64) for k in ("completed_at", "created_at") if k in matches.columns
    ]
    if not time_cols:
        raise ValueError("A dated snapshot requires completed_at or created_at in epoch seconds.")
    valid = pl.col("winner_id").is_not_null() & pl.col("loser_id").is_not_null()
    if "walkover" in matches.columns:
        valid &= ~pl.col("walkover").fill_null(False)
    decided = matches.filter(valid).with_columns(pl.coalesce(time_cols).alias("completed_at"))
    dated = decided.filter(pl.col("completed_at").is_finite())
    prior = dated.filter(pl.col("completed_at") < cutoff).sort("completed_at", *KEY)
    if prior.select(pl.any_horizontal(pl.col(KEY).is_null()).any()).item():
        raise ValueError("A decided match needs both an event_id and a match_id.")
    if prior.select(KEY).is_duplicated().any():
        raise ValueError("Each (event_id, match_id) must identify one decided match.")
    events = prior.select("event_id").unique()
    if events.height < 2:
        raise ValueError(
            "At least two dated events before the cutoff are needed to split tournaments."
        )
    roster = participants.join(events, on="event_id", how="semi")
    if "roster_created_at" in roster.columns:
        roster = roster.filter(pl.col("roster_created_at") < cutoff)
    apps = None if appearances is None else appearances.join(prior.select(KEY), on=KEY, how="semi")
    audit = dict(
        input_matches=matches.height,
        decided_matches=decided.height,
        undated_matches=decided.height - dated.height,
        matches_at_or_after_cutoff=dated.height - prior.height,
        fitted_matches=prior.height,
        fitted_events=events.height,
    )
    return prior, roster, apps, audit


def support_counts(matches, participants, appearances, cutoff):
    """Use the ranker's own side-specific appearance / roster resolution."""
    inputs = prepare_rank_inputs(matches, participants, appearances)
    weighted = prepare_weighted_matches(inputs.matches, {}, cutoff, 0.0, 0.0)
    games = resolve_match_participants(
        weighted, inputs.participants, appearances=inputs.appearances, include_share=False
    ).matches
    counts, recent = Counter(), Counter()
    last_seen = {}
    events, opponents, teammates = defaultdict(set), defaultdict(set), defaultdict(set)
    for event, timestamp, left, right in games.select(
        "tournament_id", "ts", "winners", "losers"
    ).iter_rows():
        if (
            set(left).intersection(right)
            or len(set(left)) != len(left)
            or len(set(right)) != len(right)
        ):
            raise ValueError("A player must appear at most once in a match and on only one side.")
        for side, other in ((left, right), (right, left)):
            for player in side:
                counts[player] += 1
                recent[player] += int(timestamp >= cutoff - 90 * 86400)
                last_seen[player] = max(timestamp, last_seen.get(player, timestamp))
                events[player].add(event)
                opponents[player].update(other)
                teammates[player].update(side)
    return pl.DataFrame(
        [
            dict(
                entity_id=p,
                events=len(events[p]),
                matches=counts[p],
                matches_90d=recent[p],
                days_since_match=(cutoff - last_seen[p]) / 86400,
                opponents=len(opponents[p]),
                teammates=len(teammates[p]) - 1,
            )
            for p in sorted(counts)
        ]
    )


def fit_scores(matches, participants, appearances, config, cutoff):
    engine = LOOPREngine(config=config, now_ts=cutoff)
    result = engine.rank_entities(matches, participants, appearances=appearances)
    # An event registration alone can produce a neutral row in some configurations.
    if result.is_empty():
        return {}
    played = result.filter(pl.col("exposure") > 0)
    scores = dict(played.select("entity_id", "score").iter_rows())
    if not np.isfinite(list(scores.values())).all():
        raise ValueError("A ranking returned non-finite scores.")
    return scores


def percentile_bounds(scores):
    """Inclusive range of percentile positions for each tied score, zero at the top."""
    scores = np.round(np.asarray(scores, dtype=float), 12)
    if len(scores) < 2:
        raise ValueError("At least two scored players are needed for a relative rank.")
    scale = 100 / (len(scores) - 1)
    return tuple((rankdata(-scores, method=method) - 1) * scale for method in ("min", "max"))


def split_events(events, rng):
    """Put one of each adjacent-in-time pair in each half."""
    halves = ([], [])
    for start, side in zip(range(0, len(events), 2), rng.integers(2, size=(len(events) + 1) // 2)):
        halves[side].append(events[start])
        if start + 1 < len(events):
            halves[1 - side].append(events[start + 1])
    return halves


def top_members(scores, size):
    """Selection probabilities under a uniform tie break at the last place."""
    if len(scores) < size:
        return {}
    values = np.round(list(scores.values()), 12)
    cutoff = np.partition(values, -size)[-size]
    remaining = size - np.count_nonzero(values > cutoff)
    tie_share = remaining / np.count_nonzero(values == cutoff)
    return {
        player: 1.0 if value > cutoff else tie_share
        for player, value in zip(scores, values)
        if value >= cutoff
    }


def band_name(axis, low, high):
    if axis == "depth_pct":
        return f"{low}–{high if high is not None else 100}%"
    if high is None:
        return f"{low}+"
    return str(low) if high == low + 1 else f"{low}–{high - 1}"


def player_groups(players, event_bands=BANDS["events"]):
    all_players = np.ones(players.height, dtype=bool)
    yield "all", "all", all_players
    masks = {}
    for axis, starts in {**BANDS, "events": event_bands}.items():
        col = players[axis].to_numpy()
        masks[axis] = []
        for lo, hi in zip(starts, (*starts[1:], None)):
            mask = col >= lo
            if hi is not None:
                mask &= col < hi
            name = band_name(axis, lo, hi)
            masks[axis].append((name, mask))
            yield axis, name, mask
    for events, emask in masks["events"]:
        for depth, dmask in masks["depth_pct"]:
            yield "events_by_depth", f"{events} events / {depth}", emask & dmask


def audit_ranking(
    matches,
    participants,
    appearances,
    *,
    cutoff,
    config,
    repeats=32,
    seed=20261210,
    tolerance_pp=10.0,
    target=0.8,
    min_players=30,
    top_k=(25, 100, 250),
    event_bands=BANDS["events"],
):
    if not math.isfinite(cutoff):
        raise ValueError("cutoff must be finite.")
    if repeats < 1 or min_players < 1 or not 0 <= tolerance_pp <= 100 or not 0 < target <= 1:
        raise ValueError(
            "Use positive split and player counts, tolerance in [0,100] and target in (0,1]."
        )
    if (
        not event_bands
        or event_bands[0] != 1
        or any(b <= a for a, b in zip(event_bands, event_bands[1:]))
    ):
        raise ValueError("Event band starts must increase strictly from 1.")
    if any(size < 1 for size in top_k):
        raise ValueError("Top-list sizes must be positive.")
    overlap = {size: [] for size in sorted(set(top_k))}
    matches, participants, appearances, meta = snapshot(matches, participants, appearances, cutoff)
    players = support_counts(matches, participants, appearances, cutoff)
    ids = players["entity_id"].to_list()
    positions = {p: i for i, p in enumerate(ids)}
    full = fit_scores(matches, participants, appearances, config, cutoff)
    full_score = np.array([full.get(p, np.nan) for p in ids])
    ranked = np.isfinite(full_score)
    if ranked.sum() < 2:
        raise ValueError("The full snapshot has fewer than two scored players.")
    depth = np.full(len(ids), np.nan)
    low, high = percentile_bounds(full_score[ranked])
    depth[ranked] = (low + high) / 2
    sequence = (
        matches.group_by("event_id")
        .agg(pl.col("completed_at").min())
        .sort("completed_at", "event_id")["event_id"]
        .to_list()
    )
    movement = np.full((repeats, len(ids)), np.nan)
    both = np.zeros_like(movement, dtype=bool)
    rng = np.random.default_rng(seed)
    for index in range(repeats):
        halves = []
        for part in split_events(sequence, rng):
            keep = pl.col("event_id").is_in(part)
            halves.append(
                fit_scores(
                    matches.filter(keep),
                    participants.filter(keep),
                    None if appearances is None else appearances.filter(keep),
                    config,
                    cutoff,
                )
            )
        common = sorted(full.keys() & halves[0].keys() & halves[1].keys() & positions.keys())
        columns = [positions[p] for p in common]
        both[index, columns] = True
        for size, samples in overlap.items():
            left, right = (top_members(scores, size) for scores in halves)
            if left and right:
                samples.append(sum(prob * right.get(p, 0.0) for p, prob in left.items()) / size)
        if len(common) < 2:
            continue
        a, b = [percentile_bounds([ratings[p] for p in common]) for ratings in halves]
        # A wide tie should not count as a precisely reproduced rank.
        change = np.maximum(a[1] - b[0], b[1] - a[0])
        movement[index, columns] = change
    comparable = np.isfinite(movement)
    stable = comparable & (movement <= tolerance_pp)
    players = players.with_columns(
        pl.Series("score", full_score, nan_to_null=True),
        pl.Series("depth_pct", depth, nan_to_null=True),
        pl.Series("both_fraction", both.mean(axis=0)),
        pl.Series("comparable_fraction", comparable.mean(axis=0)),
        pl.Series("stable_fraction", stable.mean(axis=0)),
        pl.Series(
            "median_move_pp",
            [
                float(np.median(col[np.isfinite(col)])) if np.isfinite(col).any() else None
                for col in movement.T
            ],
            dtype=pl.Float64,
        ),
    )
    rows = []
    groups = list(player_groups(players, event_bands))
    for axis, band, mask in groups:
        n = int(mask.sum())
        if n:
            split_rates = stable[:, mask].mean(axis=1)
            finite_moves = movement[:, mask][comparable[:, mask]]
            lo, hi = np.quantile(split_rates, [0.1, 0.9])
            rows.append(
                dict(
                    axis=axis,
                    band=band,
                    players=n,
                    full_ranked=int(ranked[mask].sum()),
                    both_fraction=float(both[:, mask].mean()),
                    comparable_fraction=float(comparable[:, mask].mean()),
                    stable_fraction=float(split_rates.mean()),
                    split_p10=float(lo),
                    split_p90=float(hi),
                    median_move_pp=float(np.median(finite_moves)) if finite_moves.size else None,
                )
            )
    bands = pl.DataFrame(rows)
    # Require a contiguous passing tail. An empty or too-small higher band provides no evidence.
    observed = {r["band"]: r for r in rows if r["axis"] == "events"}
    threshold = None
    for label in reversed([band for axis, band, mask in groups if axis == "events"]):
        if label not in observed:
            if threshold is None:
                continue
            break
        row = observed[label]
        if row["players"] < min_players or row["split_p10"] < target:
            break
        threshold = label
    meta.update(
        cutoff=cutoff,
        seed=seed,
        splits=repeats,
        tolerance_pp=tolerance_pp,
        target=target,
        min_players=min_players,
        event_band_starts=list(event_bands),
        appeared_players=len(ids),
        full_ranked=int(ranked.sum()),
        event_band_meeting_rule=threshold,
        config=asdict(config),
    )
    meta["top_k_overlap"] = [
        dict(
            k=size,
            valid_splits=len(samples),
            mean=float(np.mean(samples)) if samples else None,
            p10=float(np.quantile(samples, 0.1)) if samples else None,
            p90=float(np.quantile(samples, 0.9)) if samples else None,
        )
        for size, samples in overlap.items()
    ]
    return players, bands, meta


def weighted_pairs(scores, outcomes, weights):
    order = np.argsort(scores, kind="stable")
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(scores[order]))]
    positive = np.add.reduceat(weights[:, order] * outcomes[order], starts, axis=1)
    negative = np.add.reduceat(weights[:, order] * (1 - outcomes[order]), starts, axis=1)
    wins = np.sum(positive * (np.cumsum(negative, axis=1) - 0.5 * negative), axis=1)
    return wins, positive.sum(axis=1) * negative.sum(axis=1)


def peer_agreement(players, labels, *, bootstrap=1000, seed=20261210, event_bands=BANDS["events"]):
    """Compare pass/fail pairs within the same predeclared peer stratum and support band."""
    if bootstrap < 1:
        raise ValueError("bootstrap must be positive.")
    if "stratum" not in labels.columns:
        labels = labels.with_columns(pl.lit("all").alias("stratum"))
    keys = ["entity_id", "stratum"]
    if labels.select(pl.any_horizontal(pl.col(*keys, "passed").is_null()).any()).item():
        raise ValueError("Each label needs an entity_id, stratum and 0/1 outcome.")
    if not set(labels["passed"].unique()) <= {0, 1} or labels.select(keys).is_duplicated().any():
        raise ValueError("Provide one binary passed value for each (entity_id, stratum).")
    methods = ["score"] + (["baseline_score"] if "baseline_score" in labels.columns else [])
    columns = keys + ["passed"] + methods[1:]
    matched = (
        labels.select(columns)
        .join(players, on="entity_id", how="inner")
        .filter(pl.all_horizontal([pl.col(k).is_finite() for k in methods]))
        .sort(*keys)
    )
    counts = dict(
        input_label_rows=labels.height,
        matched_label_rows=matched.height,
        matched_label_players=matched["entity_id"].n_unique(),
        unmatched_label_rows=labels.height - matched.height,
    )
    counts["bootstrap_draws"] = bootstrap
    population = {
        (axis, band): int(mask.sum())
        for axis, band, mask in player_groups(players, event_bands)
        if axis != "events_by_depth"
    }
    if matched.is_empty():
        return [
            dict(
                axis=axis,
                band=band,
                population_players=n,
                label_rows=0,
                label_players=0,
                coverage_fraction=0.0,
                eligible_pairs=0,
                passers=0,
                failers=0,
                score=None,
            )
            for (axis, band), n in population.items()
            if n
        ], counts
    ids, inverse = np.unique(matched["entity_id"].to_numpy(), return_inverse=True)
    rng = np.random.default_rng(seed)
    sampled = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=bootstrap)
    weights = np.vstack([np.ones(len(ids), dtype=int), sampled])[:, inverse]
    y = matched["passed"].to_numpy().astype(int)
    strata = matched["stratum"].to_numpy()
    scores = {k: np.round(matched[k].to_numpy(), 12) for k in methods}
    results = []
    # The overall row and each one-dimensional band are separate summaries.
    for axis, band, mask in player_groups(matched, event_bands):
        if axis == "events_by_depth" or not population[axis, band]:
            continue
        wins = {k: np.zeros(bootstrap + 1) for k in methods}
        pairs = np.zeros(bootstrap + 1)
        eligible = np.zeros(len(y), dtype=bool)
        for level in np.unique(strata[mask]):
            ix = np.flatnonzero(mask & (strata == level))
            if len(np.unique(y[ix])) != 2:
                continue
            eligible[ix] = True
            for k in methods:
                win, possible = weighted_pairs(scores[k][ix], y[ix], weights[:, ix])
                wins[k] += win
            pairs += possible
        labelled_players = len(np.unique(inverse[mask]))
        n = population[axis, band]
        row = dict(
            axis=axis,
            band=band,
            population_players=n,
            label_rows=int(mask.sum()),
            label_players=labelled_players,
            coverage_fraction=labelled_players / n,
            eligible_pairs=int(pairs[0]),
            passers=len(np.unique(inverse[eligible & (y == 1)])),
            failers=len(np.unique(inverse[eligible & (y == 0)])),
        )
        valid = pairs[1:] > 0
        row["valid_draws"] = int(valid.sum())
        estimates = {
            k: np.divide(v, pairs, out=np.full_like(v, np.nan), where=pairs > 0)
            for k, v in wins.items()
        }
        if "baseline_score" in estimates:
            estimates["paired_delta"] = estimates["score"] - estimates["baseline_score"]
        for k, values in estimates.items():
            row[k] = float(values[0]) if pairs[0] else None
            # Tiny single-class clusters can give spuriously point-sized bootstrap intervals.
            enough = min(row["passers"], row["failers"]) >= 5 and valid.mean() >= 0.9
            lo, hi = np.quantile(values[1:][valid], [0.025, 0.975]) if enough else (None, None)
            row[k + "_lo"], row[k + "_hi"] = lo, hi
        results.append(row)
    return results, counts


def ranking_config(recipe):
    config = ExposureLogOddsConfig()
    if recipe == "sendou-180d":
        from loopr.core.config import DecayConfig

        config.decay = DecayConfig(half_life_days=180.0)
        config.engine.score_decay_delay_days = 180.0
        config.tick_tock.max_ticks = 5
        config.tick_tock.convergence_tol = 0.01
        config.tick_tock.influence_method = "log_top_20_sum"
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matches", type=Path, required=True)
    parser.add_argument("--participants", type=Path, required=True)
    parser.add_argument("--appearances", type=Path)
    parser.add_argument(
        "--cutoff",
        type=float,
        required=True,
        help="Exclusive UTC epoch seconds, also used for decay.",
    )
    parser.add_argument("--recipe", choices=("default", "sendou-180d"), default="default")
    parser.add_argument(
        "--labels",
        type=Path,
        help="CSV/Parquet with entity_id, passed (0/1), optional stratum and baseline_score.",
    )
    parser.add_argument("--splits", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--tolerance-pp", type=float, default=10.0)
    parser.add_argument("--target", type=float, default=0.8)
    parser.add_argument("--min-players", type=int, default=30)
    parser.add_argument(
        "--event-bands",
        type=int,
        nargs="+",
        default=BANDS["events"],
        help="Lower edges for distinct-event bands.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        nargs="+",
        default=[25, 100, 250],
        help="Independent leaderboard sizes to compare.",
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=1000,
        help="Player-cluster resamples for optional peer labels.",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    players, bands, summary = audit_ranking(
        _read_table(args.matches),
        _read_table(args.participants),
        _read_table(args.appearances) if args.appearances else None,
        cutoff=args.cutoff,
        config=ranking_config(args.recipe),
        repeats=args.splits,
        seed=args.seed,
        tolerance_pp=args.tolerance_pp,
        target=args.target,
        min_players=args.min_players,
        top_k=args.top_k,
        event_bands=args.event_bands,
    )
    labels, summary["labels"] = (
        peer_agreement(
            players,
            _read_table(args.labels),
            bootstrap=args.bootstrap,
            seed=args.seed,
            event_bands=args.event_bands,
        )
        if args.labels
        else ([], None)
    )
    args.out.mkdir(parents=True, exist_ok=True)
    players.write_csv(args.out / "players.csv")
    bands.write_csv(args.out / "stability.csv")
    peer_table = (
        pl.from_dicts(labels, infer_schema_length=None)
        if labels
        else pl.DataFrame(
            schema={
                "axis": pl.String,
                "band": pl.String,
                "label_rows": pl.Int64,
                "eligible_pairs": pl.Int64,
            }
        )
    )
    peer_table.write_csv(args.out / "peer_agreement.csv")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(
        bands.filter(pl.col("axis") == "events").select(
            "band", "players", "both_fraction", "stable_fraction", "split_p10"
        )
    )
    print(
        "First event band meeting the reproducibility rule:",
        summary["event_band_meeting_rule"] or "none observed",
    )


if __name__ == "__main__":
    main()
