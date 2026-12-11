"""Leave-One-Match-Out (LOO) Analyzer for ExposureLogOddsEngine.

This module implements exact, efficient leave-one-match-out impact analysis
using low-rank PageRank updates via Sherman-Morrison-Woodbury formula.
"""

from __future__ import annotations

import logging
import operator
from collections import defaultdict
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from functools import cached_property
from threading import Lock
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import polars as pl
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from loopr.core.constants import TELEPORT_EPSILON

from . import _loo_numba
from ._adaptive_loo import adaptive_pagerank

logger = logging.getLogger(__name__)

EPS = 1e-15
DANGLING_EPS = 1e-12


@dataclass(frozen=True, slots=True)
class EntityMatchRef:
    """Compact reference from an entity to one of its matches."""

    match_id: int
    is_win: bool
    event_id: int | None = None


@dataclass(slots=True)
class CachedMatch:
    """Compact per-match cache for exact LOO updates."""

    winner_indices: np.ndarray
    loser_indices: np.ndarray
    participant_indices: np.ndarray
    pair_weight: float
    sigma: float

    def triplets(self, graph: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Materialize sparse triplets for the requested graph on demand."""
        if self.winner_indices.size == 0 or self.loser_indices.size == 0:
            empty_i32 = np.array([], dtype=np.int32)
            empty_f64 = np.array([], dtype=np.float64)
            return empty_i32, empty_i32, empty_f64

        if graph == "win":
            rows = np.repeat(
                self.winner_indices, self.loser_indices.size
            ).astype(np.int32, copy=False)
            cols = np.tile(
                self.loser_indices, self.winner_indices.size
            ).astype(np.int32, copy=False)
        elif graph == "loss":
            rows = np.repeat(
                self.loser_indices, self.winner_indices.size
            ).astype(np.int32, copy=False)
            cols = np.tile(
                self.winner_indices, self.loser_indices.size
            ).astype(np.int32, copy=False)
        else:
            raise ValueError(f"Unknown graph {graph}")

        weights = np.full(rows.size, self.pair_weight, dtype=np.float64)
        return rows, cols, weights

    def delta_rho(self, n: int, *, use_numba: bool = False) -> np.ndarray | None:
        """Materialize the dense teleport delta only when exact solve needs it."""
        if self.sigma == 0.0 or self.participant_indices.size == 0:
            return None

        if use_numba and _loo_numba.NUMBA_AVAILABLE:
            return _loo_numba.delta_rho_numba(
                self.participant_indices,
                self.sigma,
                n,
            )

        delta = np.zeros(n, dtype=np.float64)
        delta[self.participant_indices] -= self.sigma
        return delta

    def estimated_bytes(self) -> int:
        """Approximate in-memory footprint of the cached record."""
        return (
            self.winner_indices.nbytes
            + self.loser_indices.nbytes
            + self.participant_indices.nbytes
            + 16
        )


# -------------------------
# Linear Solver Backend
# -------------------------


class LinearSolveBackend:
    """
    Pre-factorized solver for (I - alpha A) X = B with reusable solves.
    method:
      - 'splu'   : sparse LU (fastest, most robust)
      - 'gmres'  : GMRES with ILU preconditioner (less memory if LU is large)
    """

    def __init__(
        self, adjacency_csc: sp.csc_matrix, alpha: float, method: str = "splu",
        *, defer: bool = False,
    ):
        if method not in ("splu", "gmres"):
            raise ValueError(f"Unknown method {method}")
        self.num_nodes = adjacency_csc.shape[0]
        self._matrix = adjacency_csc
        self._alpha = alpha
        self._method = method
        self._solve = None
        self._prepare_lock = Lock()
        if not defer:
            self.prepare()

    def prepare(self) -> None:
        """Factorize once, including when concurrent queries need an exact fallback."""
        if self._solve is None:
            with self._prepare_lock:
                if self._solve is None:
                    self._solve = self._factorize()

    def _factorize(self):
        system_matrix = sp.eye(self.num_nodes, format="csc") - self._alpha * self._matrix
        if self._method == "splu":
            return spla.splu(system_matrix).solve
        else:
            ilu = spla.spilu(system_matrix, drop_tol=1e-4, fill_factor=10)
            preconditioner = spla.LinearOperator(
                system_matrix.shape, matvec=lambda x: ilu.solve(x)
            )

            def _solve(rhs):
                if rhs.ndim == 1:
                    rhs = rhs[:, None]
                solution = np.empty_like(rhs, dtype=float)
                for col_idx in range(rhs.shape[1]):
                    x, info = spla.gmres(
                        system_matrix,
                        rhs[:, col_idx],
                        M=preconditioner,
                        tol=1e-10,
                        restart=50,
                        maxiter=200,
                    )
                    if info != 0:
                        logger.warning(
                            f"GMRES did not fully converge (col {col_idx}, info={info})"
                        )
                    solution[:, col_idx] = x
                return solution

            return _solve

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        """Return X solving (I - alpha A) X = rhs. Accepts (n,) or (n,k)."""
        if self._solve is None:
            self.prepare()
        return self._solve(rhs)


# -------------------------
# Matrix Construction Helpers
# -------------------------


def _normalize_and_fill_dangling(adjacency_csr, teleport_vector):
    """Efficiently normalize columns and fill dangling with teleport vector."""
    adjacency = adjacency_csr.tocsc()
    col_sums = np.asarray(adjacency.sum(axis=0)).ravel()
    counts = np.diff(adjacency.indptr)
    inverse_sums = np.zeros_like(col_sums, dtype=float)
    nonzero_mask = col_sums > 0
    inverse_sums[nonzero_mask] = 1.0 / col_sums[nonzero_mask]
    adjacency.data *= inverse_sums.repeat(counts)

    if (~nonzero_mask).any():
        dangling_cols = np.where(~nonzero_mask)[0]
        data = np.tile(teleport_vector, len(dangling_cols))
        row_idx = np.tile(np.arange(len(teleport_vector)), len(dangling_cols))
        col_idx = np.repeat(dangling_cols, len(teleport_vector))
        dangling_matrix = sp.csc_matrix(
            (data, (row_idx, col_idx)), shape=adjacency.shape
        )
        adjacency = adjacency + dangling_matrix
    return adjacency, col_sums


def _without_dangling_fill(
    filled_csc: sp.csc_matrix, col_sums: np.ndarray
) -> sp.csr_matrix:
    """Return the transition with its teleport-filled dangling columns left empty."""
    counts = np.diff(filled_csc.indptr)
    kept = col_sums > 0
    entries = np.repeat(kept, counts)
    indptr = np.concatenate(([0], np.cumsum(np.where(kept, counts, 0))))
    return sp.csc_matrix(
        (filled_csc.data[entries], filled_csc.indices[entries], indptr),
        shape=filled_csc.shape,
    ).tocsr()


def get_sparse_matrices(
    engine,
    matches_df: pl.DataFrame,
    node_to_idx: dict[int, int],
    teleport_vector: np.ndarray,
) -> tuple[sp.csc_matrix, sp.csc_matrix, np.ndarray, np.ndarray]:
    """
    Build sparse adjacency matrices from engine state with dangling redistribution.

    Returns:
        A_win: Win graph adjacency (column-stochastic with dangling → teleport)
        A_loss: Loss graph adjacency (column-stochastic with dangling → teleport)
        T_win: Raw column sums for win graph
        T_loss: Raw column sums for loss graph
    """
    from loopr.core import build_exposure_triplets

    rows, cols, data = build_exposure_triplets(matches_df, node_to_idx)
    num_nodes = len(node_to_idx)

    adjacency_win_raw = sp.csr_matrix(
        (data, (rows, cols)), shape=(num_nodes, num_nodes)
    )
    adjacency_win, col_sums_win = _normalize_and_fill_dangling(
        adjacency_win_raw, teleport_vector
    )

    adjacency_loss_raw = sp.csr_matrix(
        (data, (cols, rows)), shape=(num_nodes, num_nodes)
    )
    adjacency_loss, col_sums_loss = _normalize_and_fill_dangling(
        adjacency_loss_raw, teleport_vector
    )

    return adjacency_win, adjacency_loss, col_sums_win, col_sums_loss


def _select_match(
    matches_df: pl.DataFrame, match_id: int, event_id: int | None
) -> pl.DataFrame:
    matches = matches_df.filter(pl.col("match_id") == match_id)
    if event_id is not None:
        if "tournament_id" not in matches.columns:
            return matches.clear()
        matches = matches.filter(pl.col("tournament_id") == event_id)
    if matches.height > 1:
        raise ValueError(
            f"Ambiguous match_id {match_id}. Use a unique event_id/match_id pair."
        )
    return matches


def exposures_for_match(
    match_id: int,
    matches_df: pl.DataFrame,
    players_df: pl.DataFrame,
    node_to_idx: dict[int, int],
    graph: str = "win",
    *,
    event_id: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns triplets (rows_i, cols_j, raw_weights) for a specific match.

    Args:
        match_id: Match identifier
        matches_df: Processed matches with winners/losers lists
        players_df: Player data (not used in current implementation)
        node_to_idx: Mapping from player IDs to node indices
        graph: "win" or "loss" to specify which graph

    Returns:
        rows_i: Destination node indices
        cols_j: Source node indices
        raw_weights: Raw edge weights for this match
    """
    # Get match data
    match = _select_match(matches_df, match_id, event_id)
    if match.is_empty():
        return np.array([]), np.array([]), np.array([])

    match_data = match.to_dicts()[0]

    # Extract match weight (includes time decay and tournament influence)
    # Check for different possible column names
    if "weight" in match_data:
        match_weight = float(match_data["weight"])
    elif "w_m" in match_data:
        match_weight = float(match_data["w_m"])
    else:
        # Fallback: try to find any weight-like column
        logger.warning(f"No weight column found for match {match_id}")
        return np.array([]), np.array([]), np.array([])

    # Get winner and loser player IDs
    winners = match_data.get("winners", [])
    losers = match_data.get("losers", [])

    # Ensure they are lists
    if not isinstance(winners, list):
        winners = [winners] if winners is not None else []
    if not isinstance(losers, list):
        losers = [losers] if losers is not None else []

    # Map to node indices
    winner_indices = [node_to_idx[w] for w in winners if w in node_to_idx]
    loser_indices = [node_to_idx[l] for l in losers if l in node_to_idx]

    if graph == "win":
        # Win graph: edges from losers to winners
        rows_i = []
        cols_j = []
        raw_weights = []

        for winner_idx in winner_indices:
            for loser_idx in loser_indices:
                rows_i.append(winner_idx)
                cols_j.append(loser_idx)
                # Raw weight per edge (distributed across all pairs)
                raw_weights.append(match_weight / (len(winners) * len(losers)))

        return (
            np.array(rows_i, dtype=np.int32),
            np.array(cols_j, dtype=np.int32),
            np.array(raw_weights, dtype=np.float64),
        )

    else:  # graph == "loss"
        # Loss graph: edges from winners to losers
        rows_i = []
        cols_j = []
        raw_weights = []

        for loser_idx in loser_indices:
            for winner_idx in winner_indices:
                rows_i.append(loser_idx)
                cols_j.append(winner_idx)
                raw_weights.append(match_weight / (len(winners) * len(losers)))

        return (
            np.array(rows_i, dtype=np.int32),
            np.array(cols_j, dtype=np.int32),
            np.array(raw_weights, dtype=np.float64),
        )


def _compute_total_exposure_mass(matches_df: pl.DataFrame, n: int) -> float:
    """
    Compute the normalization used by the fitted exposure teleport vector.
    """
    total = 0.0
    for row in matches_df.iter_rows(named=True):
        share = float(row.get("share", 0.0))
        winners = row.get("winners", []) or []
        losers = row.get("losers", []) or []
        if not isinstance(winners, list):
            winners = [winners] if winners is not None else []
        if not isinstance(losers, list):
            losers = [losers] if losers is not None else []
        total += share * (len(winners) + len(losers))
    return total + n * TELEPORT_EPSILON


def delta_rho_for_match(
    match_id: int,
    matches_df: pl.DataFrame,
    players_df: pl.DataFrame,
    node_to_idx: dict[int, int],
    total_exposure: float,
    *,
    event_id: int | None = None,
) -> np.ndarray | None:
    """
    Returns the change in teleport vector if this match is removed.

    Computes change in normalized space: delta = -sigma for each participant,
    where sigma = share / total_exposure.

    Args:
        match_id: Match identifier
        matches_df: Processed matches with share values
        players_df: Player data (not used in current implementation)
        node_to_idx: Mapping from player IDs to node indices
        total_exposure: Total exposure mass E

    Returns:
        Delta rho vector (negative values since we're removing)
    """
    match = _select_match(matches_df, match_id, event_id)
    if match.is_empty():
        return np.zeros(len(node_to_idx))

    match_data = match.to_dicts()[0]

    # Get share value for this match
    share = float(match_data.get("share", 0.0))
    if share == 0.0:
        return None  # No teleport change

    # Get all players involved
    winners = match_data.get("winners", [])
    losers = match_data.get("losers", [])

    if not isinstance(winners, list):
        winners = [winners] if winners is not None else []
    if not isinstance(losers, list):
        losers = [losers] if losers is not None else []

    # Compute change in normalized space
    sigma = share / total_exposure
    delta_rho = np.zeros(len(node_to_idx))

    # Each participant loses sigma in the normalized space
    for player_id in winners + losers:
        if player_id in node_to_idx:
            idx = node_to_idx[player_id]
            delta_rho[idx] -= sigma

    return delta_rho


# -------------------------
# Block Resolvent Solver
# -------------------------


def block_resolvent_fixed_point(
    A_csc: sp.csc_matrix,
    alpha: float,
    U: np.ndarray,
    tol: float = 1e-10,
    max_iter: int = 400,
) -> np.ndarray:
    """
    Solve (I - alpha A) X = U for multiple RHS using fixed-point iteration.

    Uses contractive fixed-point: X_{t+1} = alpha * A @ X_t + U
    Converges linearly since ||alpha*A||_1 <= alpha < 1

    Args:
        A_csc: (n,n) CSC sparse, column-stochastic
        alpha: Damping factor
        U: (n,m) dense RHS matrix
        tol: Convergence tolerance
        max_iter: Maximum iterations

    Returns:
        X = (I - alpha A)^{-1} U
    """
    n, m = U.shape
    X = np.zeros((n, m), dtype=U.dtype)

    for it in range(max_iter):
        X_new = alpha * (A_csc @ X) + U

        # Relative 1-norm stopping criterion
        num = np.linalg.norm(X_new - X, ord=1)
        den = 1.0 + np.linalg.norm(X_new, ord=1)

        if num < tol * den:
            return X_new

        X = X_new

    logger.warning(
        f"Fixed-point iteration did not converge in {max_iter} iterations"
    )
    return X


def block_resolvent_neumann(
    A_csc: sp.csc_matrix,
    alpha: float,
    U: np.ndarray,
    *,
    steps: int,
) -> np.ndarray:
    """
    Truncated Neumann approximation of (I - alpha A)^-1 U.

    This is a benchmark-oriented approximation path for explanation ranking.
    It trades exactness for a fixed number of sparse matvecs.
    """
    if U.ndim == 1:
        U = U[:, None]

    X = U.astype(float, copy=True)
    term = X.copy()
    for _ in range(1, max(steps, 1)):
        term = alpha * (A_csc @ term)
        X += term
    return X


# -------------------------
# Column Update Construction
# -------------------------


def build_U_alpha_for_graph(
    A_csc: sp.csc_matrix,
    T_col_raw: np.ndarray,
    rho: np.ndarray,
    rho_new: np.ndarray,  # New teleport after removal
    alpha: float,
    rows: np.ndarray,
    cols: np.ndarray,
    weights: np.ndarray,
    n: int,
) -> tuple[List[int], np.ndarray]:
    """
    Build per-source-column updates u_j for a match removal.

    Args:
        A_csc: Current adjacency matrix (column-stochastic)
        T_col_raw: Raw column sums before normalization
        rho: Teleport vector
        alpha: Damping factor
        rows, cols, weights: Match triplets
        n: Number of nodes

    Returns:
        j_list: List of affected source columns
        U: (n, k) matrix with columns alpha*u_j
    """
    # Group match contributions by source column j
    by_col = {}
    for i, j, w in zip(rows, cols, weights):
        if T_col_raw[j] <= 0:
            # Raw column sum was zero; skip
            continue
        by_col.setdefault(int(j), []).append((int(i), float(w)))

    j_list = sorted(by_col.keys())
    k = len(j_list)

    if k == 0:
        return j_list, np.zeros((n, 0), dtype=float)

    U = np.zeros((n, k), dtype=float)

    for c, j in enumerate(j_list):
        entries = by_col[j]
        Tj = float(T_col_raw[j])

        # Current normalized column a_j (dense)
        aj = np.zeros(n, dtype=float)
        start, end = A_csc.indptr[j], A_csc.indptr[j + 1]
        aj[A_csc.indices[start:end]] = A_csc.data[start:end]

        sum_w = sum(w for (_i, w) in entries)
        delta = sum_w / Tj  # Fraction of column mass removed

        if delta >= 1.0 - DANGLING_EPS:
            # Column becomes dangling -> replace with rho_new
            u = rho_new - aj
        else:
            # Normal update
            rj = np.zeros(n, dtype=float)
            for i, w in entries:
                rj[i] += w / Tj
            scale = 1.0 / (1.0 - delta)
            u = scale * (delta * aj - rj)

        U[:, c] = alpha * u

    return j_list, U


# -------------------------
# Exact Rank-k Update
# -------------------------


def loo_update_graph_exact(
    A_csc: sp.csc_matrix,
    s: np.ndarray,
    rho: np.ndarray,
    alpha: float,
    T_col_raw: np.ndarray,
    match_rows: np.ndarray,
    match_cols: np.ndarray,
    match_weights: np.ndarray,
    delta_rho_vec: Optional[np.ndarray] = None,
    tol: float = 1e-10,
    max_iter: int = 400,
    R_solve=None,  # Pre-factorized solver for (I - alpha A)^{-1}
    solve_strategy: str = "exact",
    combine_rhs: bool = True,
    approx_steps: int = 3,
    check_conditioning: bool = False,
    score_target: tuple[int, float, float] | None = None,
    power_matrix: sp.csr_matrix | None = None,
) -> tuple[np.ndarray, Dict[str, Any]]:
    """
    LOO update for a single match on a single PageRank vector.

    Returns:
        s_new: Updated PageRank vector
        aux: Dictionary with auxiliary information
    """
    n = A_csc.shape[0]

    # Compute new teleport first if needed
    if delta_rho_vec is not None and np.any(delta_rho_vec):
        rho_tmp = rho + delta_rho_vec
        rho_tmp = np.maximum(rho_tmp, 0.0)  # Enforce non-negativity
        total = float(rho_tmp.sum())
        rho_new = rho_tmp / total if total > 0.0 else rho.copy()
    else:
        rho_new = rho

    if solve_strategy == "adaptive":
        result = adaptive_pagerank(
            A_csc if power_matrix is None else power_matrix, s, rho_new, alpha,
            T_col_raw, match_rows, match_cols, match_weights,
            score_target, approx_steps, DANGLING_EPS,
        )
        if result is not None:
            rank, info = result
            return rank, {
                **info, "rho_new": rho_new,
                "teleport_applied": bool(np.any(rho_new != rho)),
            }
        solve_strategy = "exact"

    # Build per-column updates
    j_list, U = build_U_alpha_for_graph(
        A_csc,
        T_col_raw,
        rho,
        rho_new,
        alpha,
        match_rows,
        match_cols,
        match_weights,
        n,
    )
    k = U.shape[1]
    # The same change in rho drives the restart term and every column that
    # was already dangling. They share one resolvent right-hand side.
    prior_change = rho_new - rho
    teleport_applied = bool(np.any(prior_change))
    if solve_strategy == "power":
        if not (0 <= alpha < 1) or approx_steps < 1:
            raise ValueError("Power updates require 0 <= alpha < 1 and at least one step")
        dangling = T_col_raw == 0
        prior_mass_changes = teleport_applied and dangling.any()
        restart = (1.0 - alpha) * rho_new
        updated = s
        for _ in range(approx_steps):
            previous = updated
            # Apply the updated transition to one vector without constructing it.
            updated = alpha * (A_csc @ previous) + U @ previous[j_list] + restart
            if prior_mass_changes:
                updated += (alpha * previous[dangling].sum()) * prior_change

        # A column-stochastic transition is a contraction after damping.
        bound = alpha / (1.0 - alpha) * np.linalg.norm(updated - previous, 1)
        return updated, {
            "k": k,
            "teleport_applied": teleport_applied,
            "rho_new": rho_new,
            "rank_l1_bound": float(bound),
            "solve_strategy": solve_strategy,
        }

    if k == 0 and not teleport_applied:
        return s.copy(), {"k": 0, "teleport_applied": False, "rho_new": rho}

    def _solve_rhs(rhs: np.ndarray) -> np.ndarray:
        if solve_strategy == "exact":
            if R_solve is not None:
                return R_solve(rhs)
            return block_resolvent_fixed_point(
                A_csc, alpha, rhs, tol=tol, max_iter=max_iter
            )
        if solve_strategy == "neumann":
            return block_resolvent_neumann(
                A_csc,
                alpha,
                rhs,
                steps=approx_steps,
            )
        raise ValueError(f"Unknown solve_strategy: {solve_strategy}")

    X = np.zeros((n, 0), dtype=float)
    y = None
    if combine_rhs and k > 0 and teleport_applied:
        solved = _solve_rhs(np.column_stack([U, prior_change[:, None]]))
        X = solved[:, :k]
        y = solved[:, k]
    else:
        if k > 0:
            X = _solve_rhs(U)
        if teleport_applied:
            y = _solve_rhs(prior_change[:, None])[:, 0]

    if k > 0:
        X_rows = X[j_list, :]
        K = np.eye(k, dtype=float) - X_rows
        if check_conditioning:
            try:
                cond = np.linalg.cond(K)
                if not np.isfinite(cond) or cond > 1e8:
                    logger.warning(
                        "K matrix is ill-conditioned: cond=%.3e. Results may be inaccurate.",
                        cond,
                    )
            except Exception:
                pass
        beta = np.linalg.solve(K, s[j_list])
        s_star = s + X @ beta
    else:
        K = np.zeros((0, 0), dtype=float)
        s_star = s.copy()

    if teleport_applied and y is not None:
        if k > 0:
            gamma = np.linalg.solve(K, y[j_list])
            y = y + X @ gamma
        # s_new = s_star + y * ((1-alpha) + alpha * sum(s_new[dangling])).
        # Solve that scalar equation without adding a column per dangling node.
        dangling = T_col_raw == 0
        restart = (1.0 - alpha + alpha * s_star[dangling].sum()) / (
            1.0 - alpha * y[dangling].sum()
        )
        s_star = s_star + restart * y

    return s_star, {
        "k": k,
        "teleport_applied": teleport_applied,
        "rho_new": rho_new,
        "j_list": j_list,
        "K": K,
        "solve_strategy": solve_strategy,
        "combine_rhs": combine_rhs,
    }


# -------------------------
# Main LOO Analyzer Class
# -------------------------


def _isolated_inflow_factor(
    rank: np.ndarray,
    totals: np.ndarray,
    removed_cols: np.ndarray,
    removed_weights: np.ndarray,
    alpha: float,
) -> float:
    """Compute the restart and dangling inflow per unit prior for an isolated row."""
    remaining = totals.copy()
    np.subtract.at(remaining, removed_cols, removed_weights)
    dangling_after = remaining <= DANGLING_EPS * totals
    return float(1.0 - alpha + alpha * rank[dangling_after].sum())


class LOOAnalyzer:
    """
    Leave-One-Match-Out analyzer for ExposureLogOddsEngine.

    Computes exact impact of removing a single match on entity scores
    using efficient rank-k updates instead of full PageRank recomputation.
    """

    def _check_pagerank_validity(
        self, name: str, s: np.ndarray, rho: np.ndarray
    ) -> None:
        """
        Check PageRank vector validity and log warnings for invariant violations.

        Args:
            name: Name of the PageRank vector (for logging)
            s: PageRank vector to check
            rho: Teleport vector
        """
        # Check for negative entries
        if np.any(s < -1e-12):
            min_val = float(s.min())
            logger.warning(f"{name} has negative entries: min={min_val:.3e}")

        # Check normalization
        ssum = float(s.sum())
        if not (0.9999 <= ssum <= 1.0001):
            logger.warning(f"{name} not normalized: sum={ssum:.6f}")

        # Check against theoretical lower bound
        lower_bound = (1.0 - self.alpha) * rho
        violations = s < (lower_bound - 1e-6)
        if np.any(violations):
            num_violations = int(violations.sum())
            max_violation = float((lower_bound - s)[violations].max())
            logger.debug(
                f"{name} violates (1-α)ρ bound at {num_violations} entries, max violation={max_violation:.3e}"
            )

    def __init__(
        self, engine, matches_df: pl.DataFrame, players_df: pl.DataFrame,
        *, defer_solvers: bool = False,
    ):
        """
        Initialize LOO analyzer from engine state.

        Args:
            engine: ExposureLogOddsEngine instance after rank_entities()
            matches_df: Processed matches DataFrame with winners/losers lists
            players_df: Participant DataFrame used for node expansion
        """
        # Core parameters
        self.alpha = float(engine.config.pagerank.alpha)
        self.rho = engine._last_rho.astype(float)
        self.lam = float(engine.last_result.lambda_used)
        self._log_scores = engine.config.apply_log_transform

        # Node mapping
        self.node_ids = engine.last_result.ids
        self.node_to_idx = {pid: i for i, pid in enumerate(self.node_ids)}
        self.n = len(self.node_ids)

        # Current PageRank vectors
        self.s_win = engine.last_result.win_pagerank.astype(float)
        self.s_loss = engine.last_result.loss_pagerank.astype(float)

        # Store actual scores from engine
        self.actual_scores = engine.last_result.scores.astype(float)
        self._baseline_scores = self._compute_score_vector(
            self.s_win, self.s_loss, self.rho
        )
        self._run_validity_checks = engine.logger.isEnabledFor(logging.DEBUG)

        # Build sparse matrices
        logger.info("Building sparse adjacency matrices...")
        A_win, A_loss, T_win, T_loss = get_sparse_matrices(
            engine, matches_df, self.node_to_idx, self.rho
        )
        self.A_win = A_win.tocsc()
        self.A_loss = A_loss.tocsc()
        self.T_win = T_win.astype(float)
        self.T_loss = T_loss.astype(float)

        self.matches_df = matches_df
        self.players_df = players_df

        # Compute total exposure mass for teleport updates
        self._total_exposure = _compute_total_exposure_mass(matches_df, self.n)

        # Adaptive queries can finish without ever using these factorizations.
        self._win_solver = LinearSolveBackend(
            self.A_win, self.alpha, method="splu", defer=defer_solvers
        )
        self._loss_solver = LinearSolveBackend(
            self.A_loss, self.alpha, method="splu", defer=defer_solvers
        )

        # Build match cache for fast triplet/teleport lookup
        logger.info("Building match cache...")
        self._match_cache, self._entity_match_index = self._build_match_cache()

        logger.info(
            f"LOOAnalyzer initialized: {self.n} nodes, "
            f"{self.A_win.nnz} win edges, {self.A_loss.nnz} loss edges"
        )

    def _build_match_cache(
        self,
    ) -> tuple[
        dict[int, dict[int | None, CachedMatch | None]],
        dict[int, tuple[EntityMatchRef, ...]],
    ]:
        """Pre-compute compact per-match records and entity-to-match lookup."""
        frame = self.matches_df

        def values(*names: str, default: Any) -> list:
            for name in names:
                if name in frame.columns:
                    return frame[name].to_list()
            return [default] * frame.height

        node_index = self.node_to_idx.get
        cache: dict[int, dict[int | None, CachedMatch | None]] = {}
        entity_match_index: dict[int, list[EntityMatchRef]] = defaultdict(list)

        for mid, event_id, winners, losers, weight, share in zip(
            frame["match_id"].to_list(),
            values("tournament_id", default=None),
            values("winners", default=None),
            values("losers", default=None),
            values("weight", "w_m", default=0.0),
            values("share", default=0.0),
        ):
            by_event = cache.setdefault(mid, {})
            if event_id in by_event:
                raise ValueError(
                    f"Duplicate match_id {mid} in event_id {event_id}; "
                    "leave-one-out analysis requires a unique match within each event"
                )
            winners = winners or []
            losers = losers or []
            if not isinstance(winners, list):
                winners = [winners]
            if not isinstance(losers, list):
                losers = [losers]
            weight = float(weight)
            share = float(share)

            # Rated players only, each ID beside its node index.
            won = [(p, i) for p in winners if (i := node_index(p)) is not None]
            lost = [(p, i) for p in losers if (i := node_index(p)) is not None]
            if not won or not lost:
                by_event[event_id] = None
                continue

            # One array per match: the winner and loser indices are views of it.
            participant_indices = np.array(
                [i for _, i in won] + [i for _, i in lost], dtype=np.int32
            )
            sigma = share / self._total_exposure if self._total_exposure > 0 else 0.0
            by_event[event_id] = CachedMatch(
                winner_indices=participant_indices[: len(won)],
                loser_indices=participant_indices[len(won) :],
                participant_indices=participant_indices,
                pair_weight=weight / (len(won) * len(lost)),
                sigma=float(sigma),
            )

            # Every player on one side shares a single immutable reference.
            win_ref = EntityMatchRef(match_id=mid, event_id=event_id, is_win=True)
            loss_ref = EntityMatchRef(match_id=mid, event_id=event_id, is_win=False)
            for player_id, _ in won:
                entity_match_index[player_id].append(win_ref)
            for player_id, _ in lost:
                entity_match_index[player_id].append(loss_ref)

        frozen_index = {
            entity_id: tuple(refs)
            for entity_id, refs in entity_match_index.items()
        }
        return cache, frozen_index

    def prepare_solvers(self) -> None:
        self._win_solver.prepare()
        self._loss_solver.prepare()

    @cached_property
    def _adaptive_matrices(self) -> tuple[sp.csr_matrix, sp.csr_matrix]:
        """Create row-oriented sparse matrices on the first adaptive query.

        Only the adaptive solver may use these. It scales every dangling column
        by zero and sends that mass through the prior, so the teleport fill is
        left out here. The other strategies read the fill in A_win and A_loss.
        """
        return (
            _without_dangling_fill(self.A_win, self.T_win),
            _without_dangling_fill(self.A_loss, self.T_loss),
        )

    def _compute_score_at(
        self,
        s_win: np.ndarray,
        s_loss: np.ndarray,
        rho_vec: np.ndarray,
        idx: int,
    ) -> float:
        """Compute one log-odds score from PageRank state."""
        sw = max(float(s_win[idx]), 0.0)
        sl = max(float(s_loss[idx]), 0.0)

        min_floor = 0.5 * (1.0 - self.alpha) * rho_vec[idx]
        w = max(sw, min_floor) + self.lam * rho_vec[idx]
        l = max(sl, min_floor) + self.lam * rho_vec[idx]
        return float(np.log(w / l))

    def _compute_score_vector(
        self,
        s_win: np.ndarray,
        s_loss: np.ndarray,
        rho_vec: np.ndarray,
    ) -> np.ndarray:
        """Compute the full log-odds vector for one PageRank state."""
        sw = np.maximum(s_win.astype(float, copy=False), 0.0)
        sl = np.maximum(s_loss.astype(float, copy=False), 0.0)
        min_floor = 0.5 * (1.0 - self.alpha) * rho_vec
        w = np.maximum(sw, min_floor) + self.lam * rho_vec
        l = np.maximum(sl, min_floor) + self.lam * rho_vec
        return np.log(w / l)

    def estimate_cache_bytes(self) -> int:
        """Approximate the in-memory footprint of LOO cache structures."""
        total = 0
        for by_event in self._match_cache.values():
            for match_data in by_event.values():
                if match_data is not None:
                    total += match_data.estimated_bytes()
        for refs in self._entity_match_index.values():
            total += len(refs) * 24
        return total

    def _cached_match(
        self, match_id: int, event_id: int | None
    ) -> CachedMatch | None:
        by_event = self._match_cache.get(match_id)
        if not by_event:
            return None
        if event_id is not None:
            return by_event.get(event_id)
        if len(by_event) > 1:
            raise ValueError(
                f"match_id {match_id} occurs in multiple events. Please specify event_id."
            )
        return next(iter(by_event.values()))

    def exposures_for_match(
        self, match_id: int, graph: str = "win", *, event_id: int | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Get match triplets for specified graph."""
        match_data = self._cached_match(match_id, event_id)
        if match_data is None:
            empty_i32 = np.array([], dtype=np.int32)
            empty_f64 = np.array([], dtype=np.float64)
            return empty_i32, empty_i32, empty_f64
        return match_data.triplets(graph)

    def delta_rho_for_match(
        self, match_id: int, *, event_id: int | None = None
    ) -> np.ndarray | None:
        """Get teleport vector change for match removal."""
        match_data = self._cached_match(match_id, event_id)
        if match_data is None:
            return np.zeros(self.n)
        return match_data.delta_rho(self.n)

    def node_index_for_entity(self, entity_id: int) -> Optional[int]:
        """Get node index for an entity ID."""
        return self.node_to_idx.get(entity_id, None)

    def _estimate_match_flux(
        self,
        match_id: int,
        entity_id: int,
        *,
        event_id: int | None = None,
        use_numba: bool = False,
    ) -> float:
        """
        Estimate flux for a match without full LOO computation.

        This uses the current PageRank values to estimate how much flux
        flows through the edges created by this match.

        Args:
            match_id: Match to estimate
            entity_id: Entity of interest

        Returns:
            Estimated flux magnitude
        """
        # Get cached match data
        match_data = self._cached_match(match_id, event_id)
        if match_data is None:
            return 0.0

        entity_idx = self.node_index_for_entity(entity_id)
        if entity_idx is None:
            return 0.0

        winners = match_data.winner_indices
        losers = match_data.loser_indices
        pair_weight = match_data.pair_weight
        if use_numba and _loo_numba.NUMBA_AVAILABLE:
            return float(
                _loo_numba.estimate_match_flux_numba(
                    entity_idx,
                    winners,
                    losers,
                    pair_weight,
                    self.alpha,
                    self.s_win,
                    self.s_loss,
                    self.T_win,
                    self.T_loss,
                )
            )

        total_flux = 0.0

        if np.any(winners == entity_idx):
            denom = self.T_win[losers]
            valid = denom > 0
            if np.any(valid):
                total_flux += self.alpha * pair_weight * float(
                    np.sum(self.s_win[losers[valid]] / denom[valid])
                )
        elif np.any(losers == entity_idx) and self.T_win[entity_idx] > 0:
            total_flux += (
                winners.size
                * self.alpha
                * self.s_win[entity_idx]
                * (pair_weight / self.T_win[entity_idx])
            )

        if np.any(losers == entity_idx):
            denom = self.T_loss[winners]
            valid = denom > 0
            if np.any(valid):
                total_flux += self.alpha * pair_weight * float(
                    np.sum(self.s_loss[winners[valid]] / denom[valid])
                )
        elif np.any(winners == entity_idx) and self.T_loss[entity_idx] > 0:
            total_flux += (
                losers.size
                * self.alpha
                * self.s_loss[entity_idx]
                * (pair_weight / self.T_loss[entity_idx])
            )

        return total_flux

    def _format_impact_result(
        self, match_ref: EntityMatchRef, impact: dict[str, Any]
    ) -> dict[str, Any] | None:
        if not impact["ok"]:
            return None
        return {
            "match_id": match_ref.match_id,
            "is_win": match_ref.is_win,
            "old_score": impact["old"]["score"],
            "new_score": impact["new"]["score"],
            "score_delta": impact["delta"]["score"],
            "abs_delta": abs(impact["delta"]["score"]),
            "win_pr_delta": impact["delta"]["s_win"],
            "loss_pr_delta": impact["delta"]["s_loss"],
            "event_id": match_ref.event_id,
        }

    def _solve_removed_match(
        self, match_data: CachedMatch, *, include_teleport: bool,
        solve_strategy: str = "exact", score_target: tuple[int, float, float] | None = None,
        combine_rhs: bool = True, approx_steps: int = 3, use_numba: bool = False,
        tol: float = 1e-10, max_iter: int = 400,
    ) -> tuple[tuple[np.ndarray, dict], tuple[np.ndarray, dict]]:
        """Solve for both rank vectors after removing one match."""
        rows_w, cols_w, wts_w = match_data.triplets("win")
        rows_l, cols_l, wts_l = match_data.triplets("loss")
        delta_rho = (
            match_data.delta_rho(self.n, use_numba=use_numba)
            if include_teleport
            else None
        )

        power_win, power_loss = (
            self._adaptive_matrices if solve_strategy == "adaptive" else (None, None)
        )

        s_win_new, aux_win = loo_update_graph_exact(
            self.A_win,
            self.s_win,
            self.rho,
            self.alpha,
            self.T_win,
            rows_w,
            cols_w,
            wts_w,
            delta_rho_vec=delta_rho,
            tol=tol,
            max_iter=max_iter,
            R_solve=self._win_solver.solve,
            solve_strategy=solve_strategy,
            score_target=score_target,
            power_matrix=power_win,
            combine_rhs=combine_rhs,
            approx_steps=approx_steps,
            check_conditioning=self._run_validity_checks,
        )
        if self._run_validity_checks:
            self._check_pagerank_validity(
                "s_win_new", s_win_new, aux_win.get("rho_new", self.rho)
            )

        s_loss_new, aux_loss = loo_update_graph_exact(
            self.A_loss,
            self.s_loss,
            self.rho,
            self.alpha,
            self.T_loss,
            rows_l,
            cols_l,
            wts_l,
            delta_rho_vec=delta_rho,
            tol=tol,
            max_iter=max_iter,
            R_solve=self._loss_solver.solve,
            solve_strategy=solve_strategy,
            score_target=score_target,
            power_matrix=power_loss,
            combine_rhs=combine_rhs,
            approx_steps=approx_steps,
            check_conditioning=self._run_validity_checks,
        )
        if self._run_validity_checks:
            self._check_pagerank_validity(
                "s_loss_new", s_loss_new, aux_loss.get("rho_new", self.rho)
            )

        return (s_win_new, aux_win), (s_loss_new, aux_loss)

    def _impact_of_match_on_entity_variant(
        self,
        match_id: int,
        entity_id: int,
        *,
        event_id: int | None,
        include_teleport: bool,
        solve_strategy: str = "exact",
        combine_rhs: bool = True,
        approx_steps: int = 3,
        use_numba: bool = False,
        tol: float = 1e-10,
        max_iter: int = 400,
        score_tolerance: float = 1e-3,
        shared_update: tuple[tuple[np.ndarray, dict], tuple[np.ndarray, dict]] | None = None,
    ) -> dict[str, Any]:
        k = self.node_index_for_entity(entity_id)
        if k is None:
            return {
                "ok": False,
                "reason": f"entity_id {entity_id} not found in node mapping",
            }

        match_data = self._cached_match(match_id, event_id)
        if match_data is None:
            return {
                "ok": False,
                "reason": f"match_id {match_id} not found or has no valid edges",
            }

        refs = self._entity_match_index.get(entity_id, ())
        isolated = len(refs) == 1 and k in match_data.participant_indices
        # An isolated player's exposure can reach the numerical floor. Use the
        # stationary inflow formula below directly in that case.
        adaptive = solve_strategy == "adaptive"
        graph_strategy = "exact" if adaptive and isolated else solve_strategy
        graph_target = (k, self.lam, score_tolerance / 2) if adaptive else None
        if shared_update is None:
            shared_update = self._solve_removed_match(
                match_data, include_teleport=include_teleport, solve_strategy=graph_strategy,
                score_target=graph_target, combine_rhs=combine_rhs, approx_steps=approx_steps,
                use_numba=use_numba, tol=tol, max_iter=max_iter,
            )
        (s_win_new, aux_win), (s_loss_new, aux_loss) = shared_update
        new_win, new_loss = float(s_win_new[k]), float(s_loss_new[k])
        rho_new = aux_win.get("rho_new", self.rho) if include_teleport else self.rho
        old_score = float(self.actual_scores[k])
        if graph_strategy == "exact" and isolated:
            # After a player's last match disappears, their only inflow is
            # proportional to rho_new[k]. Form the ratio before multiplying by
            # that tiny floor to avoid cancellation in the low-rank correction.
            _, cols_w, wts_w = match_data.triplets("win")
            _, cols_l, wts_l = match_data.triplets("loss")
            win_factor = _isolated_inflow_factor(
                s_win_new, self.T_win, cols_w, wts_w, self.alpha
            )
            loss_factor = _isolated_inflow_factor(
                s_loss_new, self.T_loss, cols_l, wts_l, self.alpha
            )
            new_win = float(rho_new[k] * win_factor)
            new_loss = float(rho_new[k] * loss_factor)
            new_score_computed = float(
                np.log((win_factor + self.lam) / (loss_factor + self.lam))
            )
        else:
            new_score_computed = self._compute_score_at(s_win_new, s_loss_new, rho_new, k)
        score_delta = new_score_computed - float(self._baseline_scores[k])
        new_score = old_score + score_delta

        bounds = {}
        if solve_strategy == "power":
            bounds = {
                "win_pr_l1_bound": aux_win["rank_l1_bound"],
                "loss_pr_l1_bound": aux_loss["rank_l1_bound"],
            }

        if adaptive:
            win_bound = aux_win.get("log_error_bound")
            loss_bound = aux_loss.get("log_error_bound")
            bounds.update({
                "win_steps": aux_win.get("steps", 0 if isolated else approx_steps),
                "loss_steps": aux_loss.get("steps", 0 if isolated else approx_steps),
                "win_exact": win_bound is None,
                "loss_exact": loss_bound is None,
                "win_log_error_bound": win_bound,
                "loss_log_error_bound": loss_bound,
                "score_tolerance": score_tolerance,
                "score_error_bound": (
                    win_bound + loss_bound
                    if win_bound is not None and loss_bound is not None else None
                ),
            })
        return {
            "ok": True,
            "entity_id": entity_id,
            "match_id": match_id,
            "old": {
                "score": old_score,
                "s_win": float(self.s_win[k]),
                "s_loss": float(self.s_loss[k]),
                "rho": float(self.rho[k]),
            },
            "new": {
                "score": new_score,
                "s_win": new_win,
                "s_loss": new_loss,
                "rho": float(rho_new[k]),
            },
            "delta": {
                "score": score_delta,
                "s_win": float(new_win - self.s_win[k]),
                "s_loss": float(new_loss - self.s_loss[k]),
                "rho": float(rho_new[k] - self.rho[k]),
            },
            "internals": {
                "alpha": self.alpha,
                "lambda_smooth": self.lam,
                "k_win_columns": aux_win["k"],
                "k_loss_columns": aux_loss["k"],
                "teleport_applied": aux_win["teleport_applied"]
                or aux_loss["teleport_applied"],
                "solve_strategy": solve_strategy,
                "combine_rhs": combine_rhs,
                "approx_steps": approx_steps,
                "use_numba": use_numba,
                **bounds,
            },
        }

    def impact_of_match_on_entity(
        self,
        match_id: int,
        entity_id: int,
        include_teleport: bool = True,
        tol: float = 1e-10,
        max_iter: int = 400,
        *,
        event_id: int | None = None,
    ) -> dict[str, Any]:
        """
        Compute exact change in an entity's log-odds score if match is removed.

        Args:
            match_id: Match to remove
            entity_id: Entity to analyze
            include_teleport: Whether to account for teleport vector changes
            tol: Convergence tolerance for solvers
            max_iter: Maximum iterations for solvers

        Returns:
            Dictionary with old/new scores and detailed components
        """
        return self._impact_of_match_on_entity_variant(
            match_id,
            entity_id,
            event_id=event_id,
            include_teleport=include_teleport,
            solve_strategy="exact",
            combine_rhs=True,
            approx_steps=3,
            use_numba=False,
            tol=tol,
            max_iter=max_iter,
        )

    def impacts_of_match_on_entities(
        self, match_id: int, entity_ids: Iterable[int], include_teleport: bool = True,
        *, event_id: int | None = None, perturbation_steps: int | None = None,
    ) -> list[dict[str, Any]]:
        """Share the rank vectors for exact or fixed-step perturbation reports."""
        strategy = "exact" if perturbation_steps is None else "neumann"
        steps = 3 if perturbation_steps is None else operator.index(perturbation_steps)
        if isinstance(perturbation_steps, bool) or steps < 1:
            raise ValueError("perturbation_steps must be a positive integer")
        requested = list(entity_ids)
        update = None
        if any(entity_id in self.node_to_idx for entity_id in requested):
            match = self._cached_match(match_id, event_id)
            if match is not None:
                update = self._solve_removed_match(
                    match, include_teleport=include_teleport, solve_strategy=strategy,
                    approx_steps=steps,
                )
        return [
            self._impact_of_match_on_entity_variant(
                match_id, entity_id, event_id=event_id, include_teleport=include_teleport,
                solve_strategy=strategy, approx_steps=steps, shared_update=update,
            )
            for entity_id in requested
        ]

    def impact_of_match_on_entity_variant(
        self,
        match_id: int,
        entity_id: int,
        *,
        variant: str,
        event_id: int | None = None,
        include_teleport: bool = True,
        tol: float = 1e-10,
        max_iter: int = 400,
        score_tolerance: float = 1e-3,
    ) -> dict[str, Any]:
        """Internal variant hook for benchmark and profiling experiments."""
        if variant == "adaptive":
            if not self._log_scores:
                raise ValueError("score_tolerance requires log-transformed scores")
            if not np.isfinite(score_tolerance) or score_tolerance <= 0:
                raise ValueError("score_tolerance must be positive and finite")
        variant_map = {
            "exact_separate": {
                "solve_strategy": "exact",
                "combine_rhs": False,
                "approx_steps": 3,
                "use_numba": False,
            },
            "exact_combined": {
                "solve_strategy": "exact",
                "combine_rhs": True,
                "approx_steps": 3,
                "use_numba": False,
            },
            "perturb_2": {
                "solve_strategy": "neumann",
                "combine_rhs": True,
                "approx_steps": 2,
                "use_numba": False,
            },
            "perturb_4": {
                "solve_strategy": "neumann",
                "combine_rhs": True,
                "approx_steps": 4,
                "use_numba": False,
            },
            "adaptive": {
                "solve_strategy": "adaptive",
                "combine_rhs": True,
                "approx_steps": 8,
                "use_numba": False,
            },
            "warm_start_4": {
                "solve_strategy": "power",
                "combine_rhs": False,
                "approx_steps": 4,
                "use_numba": False,
            },
            "exact_combined_numba": {
                "solve_strategy": "exact",
                "combine_rhs": True,
                "approx_steps": 3,
                "use_numba": True,
            },
        }
        if variant not in variant_map:
            raise ValueError(f"Unsupported LOO variant: {variant}")

        config = variant_map[variant]
        if config["use_numba"] and not _loo_numba.NUMBA_AVAILABLE:
            raise RuntimeError("Requested numba LOO variant but numba is unavailable")

        if variant == "adaptive":
            config["score_tolerance"] = score_tolerance
        return self._impact_of_match_on_entity_variant(
            match_id,
            entity_id,
            event_id=event_id,
            include_teleport=include_teleport,
            tol=tol,
            max_iter=max_iter,
            **config,
        )

    def analyze_entity_matches(
        self,
        entity_id: int,
        limit: Optional[int] = None,
        include_teleport: bool = True,
        use_flux_ranking: bool = True,
        parallel: bool = True,
        max_workers: int = 4,
    ) -> pl.DataFrame:
        """
        Analyze impact of matches involving an entity.

        Args:
            entity_id: Entity to analyze
            limit: Maximum number of matches to analyze
            include_teleport: Whether to account for teleport changes
            use_flux_ranking: Whether to prioritize matches by pre-computed flux
            parallel: Whether to analyze matches in parallel
            max_workers: Maximum number of parallel workers

        Returns:
            DataFrame with match impacts sorted by absolute score change
        """
        return self.analyze_entity_matches_variant(
            entity_id,
            variant="exact_combined",
            limit=limit,
            include_teleport=include_teleport,
            use_flux_ranking=use_flux_ranking,
            parallel=parallel,
            max_workers=max_workers,
        )

    def analyze_entity_matches_variant(
        self,
        entity_id: int,
        *,
        variant: str,
        limit: Optional[int] = None,
        include_teleport: bool = True,
        use_flux_ranking: bool = True,
        parallel: bool = True,
        max_workers: int = 4,
    ) -> pl.DataFrame:
        """Internal variant hook for benchmark and profiling experiments."""
        entity_matches = list(self._entity_match_index.get(entity_id, ()))
        if not entity_matches:
            return pl.DataFrame()

        if variant == "exact_combined_numba" and not _loo_numba.NUMBA_AVAILABLE:
            raise RuntimeError("Requested numba LOO variant but numba is unavailable")

        use_numba = variant == "exact_combined_numba"
        use_flux_prefilter = (
            use_flux_ranking and limit is not None and len(entity_matches) > limit
        )
        if use_flux_prefilter:
            ranked_matches = [
                (
                    ref,
                    self._estimate_match_flux(
                        ref.match_id, entity_id,
                        event_id=ref.event_id, use_numba=use_numba,
                    ),
                )
                for ref in entity_matches
            ]
            ranked_matches.sort(key=lambda item: abs(item[1]), reverse=True)
            entity_matches = [ref for ref, _flux in ranked_matches[:limit]]
        elif limit:
            entity_matches = entity_matches[:limit]

        use_parallel = parallel and max_workers > 1 and len(entity_matches) > 4

        # Analyze each match
        results = []

        if use_parallel:
            # Parallel execution
            def _impact_single(match_ref: EntityMatchRef):
                impact = self.impact_of_match_on_entity_variant(
                    match_ref.match_id,
                    entity_id,
                    variant=variant,
                    event_id=match_ref.event_id,
                    include_teleport=include_teleport,
                )
                return match_ref, impact

            with ThreadPoolExecutor(
                max_workers=min(max_workers, len(entity_matches))
            ) as ex:
                futures = [ex.submit(_impact_single, ref) for ref in entity_matches]
                for i, fut in enumerate(as_completed(futures)):
                    match_ref, impact = fut.result()
                    logger.debug(
                        "Completed match %s/%s: %s",
                        i + 1,
                        len(entity_matches),
                        match_ref.match_id,
                    )

                    row = self._format_impact_result(match_ref, impact)
                    if row is not None:
                        results.append(row)
        else:
            # Sequential execution
            for i, match_ref in enumerate(entity_matches):
                logger.debug(
                    "Analyzing match %s/%s: %s",
                    i + 1,
                    len(entity_matches),
                    match_ref.match_id,
                )

                impact = self.impact_of_match_on_entity_variant(
                    match_ref.match_id,
                    entity_id,
                    variant=variant,
                    event_id=match_ref.event_id,
                    include_teleport=include_teleport,
                )

                row = self._format_impact_result(match_ref, impact)
                if row is not None:
                    results.append(row)

        if not results:
            return pl.DataFrame()

        return pl.DataFrame(results).sort("abs_delta", descending=True)
