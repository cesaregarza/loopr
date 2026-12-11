"""Comparison-specific information in LOOPR's regularized whole-lineup design."""

import numpy as np
import polars as pl
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import lsmr

from loopr.algorithms._lineup import full_lineup_design, weighted_lineup_system
from loopr.core.connectivity import match_adjacency
from loopr.core.results import LineupPairSupport


class LineupSupportDesign:
    """Prepare the weighted columns once, on the first query for a ranked history."""

    def __init__(self, matches: pl.DataFrame, ids: list[int]) -> None:
        self.index = {entity: i for i, entity in enumerate(ids)}
        design = full_lineup_design(matches, ids)
        weighted, _ = weighted_lineup_system(design, matches["weight"].to_numpy())
        self.columns = weighted.tocsc()
        self.columns.eliminate_zeros()
        positive_games = matches.filter(pl.col("weight") > 0)
        graph = match_adjacency(positive_games, np.asarray(ids))
        _, self.labels = connected_components(graph, directed=False)

    def compare(self, entity_a: int, entity_b: int) -> LineupPairSupport:
        try:
            a, b = self.index[entity_a], self.index[entity_b]
        except KeyError as exc:
            raise ValueError(
                f"Entity {exc.args[0]} is absent from the fitted history."
            ) from exc

        first, second = self.columns[:, a], self.columns[:, b]
        different = (first - second).nnz
        same_component = bool(self.labels[a] == self.labels[b])
        fraction = None
        if same_component:
            fraction = self._remaining_fraction(a, b) if different else 1.0
        return LineupPairSupport(
            entity_a=entity_a,
            entity_b=entity_b,
            games_a=first.nnz,
            games_b=second.nnz,
            distinguishing_games=different,
            same_component=same_component,
            remaining_variance_fraction=fraction,
        )

    def _remaining_fraction(self, a: int, b: int) -> float:
        # With A = sqrt(W) X / 2 and a player contrast c, the minimum of
        # ||A.T z - c||² + ||z||² equals c.T (I + A.T A)^-1 c.
        # The dual solve uses the same unit damping as the public lineup fit.
        contrast = np.zeros(self.columns.shape[1])
        contrast[a], contrast[b] = 1.0, -1.0
        transpose = self.columns.T
        solution, status, *_ = lsmr(
            transpose,
            contrast,
            damp=1.0,
            atol=1e-11,
            btol=1e-11,
            maxiter=max(50, 2 * min(transpose.shape)),
        )
        if status not in (0, 1, 2, 4, 5):
            raise RuntimeError(
                f"Lineup comparison failed to converge (LSMR status {status})."
            )
        residual = contrast - transpose @ solution
        fraction = (residual @ residual + solution @ solution) / 2.0
        if not np.isfinite(fraction) or fraction > 1.0 + 1e-8:
            raise RuntimeError(
                "Lineup comparison returned an invalid variance fraction."
            )
        return float(min(1.0, fraction))
