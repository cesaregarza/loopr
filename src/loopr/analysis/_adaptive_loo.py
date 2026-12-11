"""Adaptive fixed-graph PageRank after one match removal."""

from __future__ import annotations

import numpy as np
from scipy.sparse import spmatrix


def _log_term_error(value, lower, upper, restart_mass, smoothing_mass):
    """Map an interval on a PageRank coordinate to one smoothed log term."""
    estimate = max(float(value), 0.5 * restart_mass) + smoothing_mass
    lower = max(restart_mass, lower) + smoothing_mass
    upper = min(1.0, upper) + smoothing_mass
    if not 0.0 < lower <= upper or estimate <= 0:
        return float("inf")
    return float(max(abs(np.log(estimate / lower)), abs(np.log(upper / estimate))))


def _residual_certificate(value, residual, alpha, restart, rho, target, guard):
    """Bound L1 rank error and the requested player's smoothed log term."""
    index, smoothing, tolerance = target
    rank = float(value[index])
    b = restart[index]
    smooth = smoothing * rho[index]
    bound = alpha / (1.0 - alpha) * np.linalg.norm(residual, 1)
    radius = bound + guard
    lower, upper = rank - radius, rank + radius
    error = _log_term_error(rank, lower, upper, b, smooth)
    if error <= tolerance or not np.all(restart > 0):
        return bound, error

    # If m*b <= r <= M*b, positivity of (I-Q)^-1 and s=(I-Q)^-1*b
    # imply m*(s-b) <= s - value <= M*(s-b) for value=F(previous).
    # Preserve this bound when a player's restart mass is near the float floor.
    minimum = min(0.0, float(np.min((residual - guard) / restart)))
    maximum = max(0.0, float(np.max((residual + guard) / restart)))
    lower = max(lower, (rank - minimum * b) / (1.0 - minimum) - guard)
    if maximum < 1:
        upper = min(upper, (rank - maximum * b) / (1.0 - maximum) + guard)
    return bound, _log_term_error(rank, lower, upper, b, smooth)


def adaptive_pagerank(
    graph: spmatrix,
    baseline: np.ndarray,
    rho: np.ndarray,
    alpha: float,
    totals: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    weights: np.ndarray,
    score_target: tuple[int, float, float] | None,
    max_steps: int,
    dangling_eps: float,
) -> tuple[np.ndarray, dict] | None:
    """Return a certified rank estimate, or None to request the exact solver.

    A column of ``graph`` whose total is zero is never read: its mass goes
    through ``rho``. Callers may therefore leave such columns empty.
    """
    if score_target is None or max_steps < 4 or not 0 <= alpha < 1:
        raise ValueError(
            "Adaptive updates require a score target, at least four steps and 0 <= alpha < 1"
        )
    n = len(rho)
    removed = np.bincount(cols, weights=weights, minlength=n)
    remaining = totals - removed
    changed = (removed > 0) & (totals > 0)
    dangling = remaining <= dangling_eps * totals
    partial = changed & ~dangling

    # Rescale partially retained columns, remove the match edges, and send all
    # dangling mass through the updated prior. This applies the new matrix
    # using one sparse matvec without constructing a dense block of columns.
    scale = np.ones(n)
    scale[dangling] = 0
    scale[partial] = totals[partial] / remaining[partial]
    retained = partial[cols]
    rows, cols = rows[retained], cols[retained]
    coefficient = weights[retained] / remaining[cols]
    restart = (1.0 - alpha) * rho
    guard = (
        (n + 32) * np.finfo(float).eps * max(1.0, float(scale.max())) / (1.0 - alpha)
    )
    current = baseline

    for step in range(1, max_steps + 1):
        flow = graph @ (scale * current)
        flow -= np.bincount(rows, weights=coefficient * current[cols], minlength=n)
        updated = alpha * flow + (1.0 - alpha + alpha * current[dangling].sum()) * rho
        residual = updated - current
        if step < 4 or step % 2:
            current, last_residual = updated, residual
            continue

        # Along the last step, the next iterate and residual are affine. The
        # smallest-L2-residual trial costs no matvec. Accept it only if its L1
        # residual improves, preserving the contraction certificate.
        difference = residual - last_residual
        denom = np.dot(difference, difference)
        if denom > 0:
            factor = np.clip(
                -np.dot(residual, difference) / denom,
                -alpha / (1.0 + alpha),
                alpha / (1.0 - alpha),
            )
            trial_residual = residual + factor * difference
            if np.linalg.norm(trial_residual, 1) < np.linalg.norm(residual, 1):
                updated = updated + factor * residual
                residual = trial_residual

        bound, log_bound = _residual_certificate(
            updated, residual, alpha, restart, rho, score_target, guard
        )
        if log_bound <= score_target[2]:
            return updated, {
                "k": int(changed.sum()),
                "rank_l1_bound": float(bound + guard),
                "solve_strategy": "adaptive",
                "log_error_bound": log_bound,
                "steps": step,
            }
        current = updated
    return None
