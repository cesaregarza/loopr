"""Optional correction for sharing a match result among teammates."""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix


def teammate_log_scores(
    matches: pl.DataFrame, sorted_ids: list[int], log_scores: np.ndarray
) -> np.ndarray:
    """Solve (I + M) q = 2s, where M averages the fitted scores of a player's lineups."""
    sides = pl.concat([
        matches.select(pl.col(side).alias("players"), "weight")
        for side in ("winners", "losers")
    ])
    sizes = sides["players"].list.len().to_numpy().astype(np.intp)
    weights = sides["weight"].to_numpy()
    if not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("Teammate averaging requires finite, nonnegative match weights.")
    if not weights.size or weights.max() == 0 or np.all(sizes == 1):
        return log_scores.copy()

    # Each side contributes its match weight to the exposure of each member.
    weights = weights / weights.max()
    columns = np.searchsorted(sorted_ids, sides["players"].explode().to_numpy())
    exposure = np.bincount(
        columns, weights=np.repeat(weights, sizes), minlength=len(sorted_ids)
    )
    root = np.sqrt(exposure)
    active = root > 0
    inv_root = np.divide(1.0, root, out=np.zeros_like(root), where=active)

    # In exposure-weighted coordinates M is B.T @ B. Store one entry per
    # appearance and apply the two factors separately even for large lineups.
    values = np.repeat(np.sqrt(weights / sizes), sizes) * inv_root[columns]
    offsets = np.r_[0, np.cumsum(sizes)]
    incidence = csr_matrix((values, columns, offsets), shape=(len(sizes), len(sorted_ids)))
    transpose = incidence.T
    current = np.zeros_like(root)
    current[active] = root[active] * log_scores[active]
    target = 2 * current
    tolerance = 1e-13 * np.linalg.norm(target)

    # I + B.T @ B has spectrum in [1, 2]. A step of 2/3 contracts the
    # residual by at least a factor of three, including on disconnected data.
    for _ in range(40):
        residual = target - current - transpose @ (incidence @ current)
        if np.linalg.norm(residual) <= tolerance:
            break
        current += (2.0 / 3.0) * residual
    return np.divide(current, root, out=log_scores.copy(), where=active)
