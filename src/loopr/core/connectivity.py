"""Connectivity helpers for resolved LOOPR comparison graphs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from loopr.core.preparation import PreparedGraphInputs, aggregate_entity_metrics


@dataclass(frozen=True)
class ConnectivityReport:
    """Summary of connected-component structure for a resolved graph."""

    component_count: int
    total_entity_count: int
    largest_component_entity_count: int
    largest_component_entity_ids: tuple[int, ...]
    largest_component_node_fraction: float | None
    largest_component_share_fraction: float | None
    largest_component_weight_fraction: float | None
    disconnected_share_fraction: float | None
    disconnected_weight_fraction: float | None

    @property
    def is_disconnected(self) -> bool:
        return self.component_count > 1


def _component_adjacency(
    sorted_ids: np.ndarray, pair_edges: pl.DataFrame
) -> csr_matrix:
    # connected_components(directed=False) traverses each stored edge both ways.
    # A stored comparison connects its endpoints even when its share is zero.
    n = len(sorted_ids)
    if pair_edges.is_empty():
        return csr_matrix((n, n), dtype=bool)

    def indices(column: str) -> np.ndarray:
        ids = pair_edges[column].to_numpy()
        if sorted_ids.dtype.kind not in "iu" or ids.dtype != sorted_ids.dtype:
            # Preserve the existing integer-ID coercion for other column types.
            node_index = {int(node): index for index, node in enumerate(sorted_ids)}
            return np.fromiter((node_index[int(node)] for node in ids), dtype=np.intp)
        positions = np.searchsorted(sorted_ids, ids)
        valid = sorted_ids[np.minimum(positions, n - 1)] == ids
        if not valid.all():
            raise KeyError(ids[~valid][0])
        return positions

    endpoints = (indices("winner_id"), indices("loser_id"))
    return csr_matrix((np.ones(pair_edges.height, dtype=bool), endpoints), shape=(n, n))


def analyze_graph_connectivity(
    graph_inputs: PreparedGraphInputs,
) -> ConnectivityReport:
    """Analyze component structure on the undirected pair-share graph."""
    entity_metrics = graph_inputs.entity_metrics.sort("id")
    if entity_metrics.is_empty():
        return _component_report(entity_metrics, csr_matrix((0, 0), dtype=bool))
    adjacency = _component_adjacency(entity_metrics["id"].to_numpy(), graph_inputs.pair_edges)
    return _component_report(entity_metrics, adjacency)


def analyze_match_connectivity(matches: pl.DataFrame) -> ConnectivityReport:
    """Connect the participants of each resolved game without expanding opponent pairs."""
    metrics = aggregate_entity_metrics(matches).sort("id")
    if metrics.is_empty():
        return _component_report(metrics, csr_matrix((0, 0), dtype=bool))
    ids = metrics["id"].to_numpy()
    return _component_report(metrics, match_adjacency(matches, ids))


def match_adjacency(matches: pl.DataFrame, ids: np.ndarray) -> csr_matrix:
    """Build one sparse star per match on the supplied sorted entity IDs."""
    if matches.is_empty():
        return csr_matrix((len(ids), len(ids)), dtype=bool)
    # Both nonempty sides belong to one component. A star on those players
    # has exactly the same connected components as the original bipartite game.
    anchors = np.searchsorted(ids, matches["winners"].list.first().to_numpy())
    players = matches.select(pl.concat_list("winners", "losers").alias("players"))["players"]
    members = np.searchsorted(ids, players.explode().to_numpy())
    endpoints = np.repeat(anchors, players.list.len().to_numpy())
    return csr_matrix(
        (np.ones(members.size, dtype=bool), (endpoints, members)),
        shape=(len(ids), len(ids)),
    )


def _component_report(entity_metrics: pl.DataFrame, adjacency: csr_matrix) -> ConnectivityReport:
    if entity_metrics.is_empty():
        return ConnectivityReport(
            component_count=0,
            total_entity_count=0,
            largest_component_entity_count=0,
            largest_component_entity_ids=(),
            largest_component_node_fraction=None,
            largest_component_share_fraction=None,
            largest_component_weight_fraction=None,
            disconnected_share_fraction=None,
            disconnected_weight_fraction=None,
        )

    node_ids = entity_metrics["id"].to_list()
    share = (
        np.array(entity_metrics["share"].to_list(), dtype=float)
        if "share" in entity_metrics.columns
        else np.ones(len(node_ids), dtype=float)
    )
    weight = (
        np.array(entity_metrics["weight"].to_list(), dtype=float)
        if "weight" in entity_metrics.columns
        else np.ones(len(node_ids), dtype=float)
    )

    if adjacency.nnz == 0:
        component_count = entity_metrics.height
        largest_idx = int(np.argmax(share))
        largest_mask = np.zeros(entity_metrics.height, dtype=bool)
        largest_mask[largest_idx] = True
        labels = np.arange(entity_metrics.height, dtype=int)
    else:
        component_count, labels = connected_components(
            adjacency,
            directed=False,
            return_labels=True,
        )
        component_share = np.bincount(labels, weights=share, minlength=component_count)
        largest_component = int(np.argmax(component_share))
        largest_mask = labels == largest_component

    if adjacency.nnz == 0:
        component_share = share
        component_weight = weight
    else:
        component_share = np.bincount(labels, weights=share, minlength=component_count)
        component_weight = np.bincount(
            labels,
            weights=weight,
            minlength=component_count,
        )

    largest_component_entity_ids = tuple(
        int(entity_id)
        for entity_id, keep in zip(node_ids, largest_mask, strict=True)
        if keep
    )
    largest_share_fraction = (
        float(component_share.max() / component_share.sum())
        if component_share.sum() > 0
        else None
    )
    largest_weight_fraction = (
        float(component_weight.max() / component_weight.sum())
        if component_weight.sum() > 0
        else None
    )
    largest_node_fraction = (
        float(largest_mask.sum() / len(node_ids)) if node_ids else None
    )

    disconnected_share_fraction = (
        None
        if largest_share_fraction is None
        else max(0.0, 1.0 - largest_share_fraction)
    )
    disconnected_weight_fraction = (
        None
        if largest_weight_fraction is None
        else max(0.0, 1.0 - largest_weight_fraction)
    )

    return ConnectivityReport(
        component_count=int(component_count),
        total_entity_count=len(node_ids),
        largest_component_entity_count=int(largest_mask.sum()),
        largest_component_entity_ids=largest_component_entity_ids,
        largest_component_node_fraction=largest_node_fraction,
        largest_component_share_fraction=largest_share_fraction,
        largest_component_weight_fraction=largest_weight_fraction,
        disconnected_share_fraction=disconnected_share_fraction,
        disconnected_weight_fraction=disconnected_weight_fraction,
    )


def filter_resolved_matches_to_entities(
    resolved_matches: pl.DataFrame,
    entity_ids: tuple[int, ...] | list[int] | set[int],
) -> pl.DataFrame:
    """Keep only resolved matches whose winners/losers stay in the given set."""
    if resolved_matches.is_empty():
        return resolved_matches

    allowed_ids = list(entity_ids)
    return resolved_matches.filter(
        pl.col("winners")
        .list.eval(pl.element().is_in(allowed_ids))
        .list.all()
        & pl.col("losers")
        .list.eval(pl.element().is_in(allowed_ids))
        .list.all()
    )
