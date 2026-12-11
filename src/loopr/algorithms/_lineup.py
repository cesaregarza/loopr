"""Whole-lineup contrast and ridge-regularized player ratings."""

from __future__ import annotations

from collections import Counter

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix, hstack
from scipy.sparse.linalg import lsmr

from loopr.algorithms._log_odds_common import (
    last_activity_from_metrics,
    reporting_exposure,
)
from loopr.core.config import ExposureLogOddsConfig
from loopr.core.preparation import (
    aggregate_entity_metrics,
    build_index_mapping,
    merged_node_ids,
)
from loopr.core.results import RankResult
from loopr.core.time import apply_inactivity_decay


def lineup_design(matches: pl.DataFrame, sorted_ids: list[int]) -> csr_matrix:
    """One row per game. Reversing the sides negates the entire row."""
    winners = matches["winners"].list.len().to_numpy().astype(float)
    losers = matches["losers"].list.len().to_numpy().astype(float)
    scale = np.sqrt(2.0 / (1.0 / winners + 1.0 / losers))
    sides = []
    for column, size in (("winners", winners), ("losers", losers)):
        count = size.astype(np.intp)
        indices = np.searchsorted(sorted_ids, matches[column].explode().to_numpy())
        sides.append(
            csr_matrix(
                (np.repeat(scale / size, count), indices, np.r_[0, np.cumsum(count)]),
                shape=(matches.height, len(sorted_ids)),
            )
        )
    return sides[0] - sides[1]


def solve_lineup_ridge(design: csr_matrix, weights: np.ndarray) -> np.ndarray:
    """Fit win directions by weighted least squares with a unit coefficient prior.

    For one-on-one games X.T W X is the weighted comparison graph Laplacian.
    LSMR works with X directly and avoids forming a dense player-by-player matrix.
    """
    weighted, root = weighted_lineup_system(design, weights)
    result = lsmr(
        weighted,
        root,
        damp=1.0,
        atol=1e-11,
        btol=1e-11,
        maxiter=max(50, 2 * min(weighted.shape)),
    )
    if result[1] not in (0, 1, 2, 4, 5):
        raise RuntimeError(f"Lineup fit failed to converge (LSMR status {result[1]}).")
    return result[0]


def weighted_lineup_system(
    design: csr_matrix, weights: np.ndarray
) -> tuple[csr_matrix, np.ndarray]:
    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("Lineup ranking requires finite, nonnegative match weights.")
    root = np.sqrt(weights)
    return design.multiply((0.5 * root)[:, None]).tocsr(), root


def _with_recurring_lineups(design: csr_matrix, matches: pl.DataFrame) -> csr_matrix:
    """Give repeated multi-player rosters their own regularized coefficients."""
    rosters = [
        (tuple(sorted(a)), tuple(sorted(b)))
        for a, b in matches.select("winners", "losers").iter_rows()
    ]
    counts = Counter()
    for (a, b), weight in zip(rosters, matches["weight"]):
        if weight > 0:
            counts.update(side for side in {a, b} if len(side) > 1)
    recurrent = {
        side: i for i, side in enumerate(sorted(s for s, n in counts.items() if n >= 2))
    }
    if not recurrent:
        return design
    rows, columns, signs = [], [], []
    for row, (a, b) in enumerate(rosters):
        for side, sign in ((a, 1.0), (b, -1.0)):
            if side in recurrent:
                rows.append(row)
                columns.append(recurrent[side])
                signs.append(sign)
    block = csr_matrix((signs, (rows, columns)), shape=(matches.height, len(recurrent)))
    return hstack((design, block), format="csr")


def full_lineup_design(matches: pl.DataFrame, ids: list[int]) -> csr_matrix:
    """Build the signed player columns and recurring full-roster columns."""
    return _with_recurring_lineups(lineup_design(matches, ids), matches)


def rank_resolved_lineups(
    matches: pl.DataFrame,
    active_entities: list[int],
    config: ExposureLogOddsConfig,
    now: float,
) -> tuple[pl.DataFrame, RankResult]:
    """Fit the selected lineup model and return the full state and visible rankings."""
    metrics = aggregate_entity_metrics(matches)
    ids = merged_node_ids(matches, active_entities, aggregated_metrics=metrics)
    index = {entity_id: i for i, entity_id in enumerate(ids)}
    mapping = build_index_mapping(index)
    design = full_lineup_design(matches, ids)
    scores = solve_lineup_ridge(design, matches["weight"].to_numpy())[: len(ids)]
    if config.engine.score_decay_rate > 0:
        last_ts = last_activity_from_metrics(metrics, mapping, len(ids), now)
        scores = apply_inactivity_decay(
            scores,
            last_ts,
            now,
            config.engine.score_decay_delay_days,
            config.engine.score_decay_rate,
        )
    if not config.apply_log_transform:
        scores = np.exp(scores)
    exposure = reporting_exposure(
        matches, index, aggregated_metrics=metrics, index_mapping=mapping
    )
    state = RankResult(scores=scores, ids=ids, exposure=exposure)
    frame = state.to_dataframe(id_column="id")
    if config.engine.min_exposure is not None:
        frame = frame.filter(pl.col("exposure") >= config.engine.min_exposure)
    frame = (
        frame.sort(["score", "id"], descending=[True, False])
        .with_row_index("player_rank", offset=1)
        .with_columns(pl.col("player_rank").cast(pl.Int64))
    )
    return frame, state
