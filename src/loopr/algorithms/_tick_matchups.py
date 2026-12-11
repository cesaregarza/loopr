"""Fixed roster membership for the tournament-strength iterations of one fit."""

from functools import cached_property

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix

from loopr.core.preparation import (
    _assign_match_rosters,
    group_team_members,
    participants_by_tournament,
)

_MATCHUP = ["tournament_id", "winner_team_id", "loser_team_id"]


class TournamentMatchups:
    """Map games to player edges through their registered team matchups.

    Everything stored here is fixed for one fit. The weights in ``games`` must
    exclude tournament strength: ``edge_weights`` applies the strengths of each
    iteration, so a strength already folded into ``games`` would count twice.
    """

    def __init__(self, games: pl.DataFrame, participants: pl.DataFrame) -> None:
        # Tick-Tock uses the registered rosters of the teams in each event.
        # Keep a real match ID for roster validation and one index per direction.
        matchups = games.unique(subset=_MATCHUP).with_row_index("matchup_index")
        resolved = _assign_match_rosters(
            matchups, group_team_members(participants), None
        )
        self.participants = participants_by_tournament(resolved)
        pairs = (
            resolved.select("losers", "winners", "matchup_index")
            .explode("losers")
            .drop_nulls("losers")
            .explode("winners")
            .drop_nulls("winners")
            .group_by("losers", "winners")
            .agg("matchup_index")
        )
        self.edges = pairs.select(
            pl.col("losers").alias("loser_user_id"),
            pl.col("winners").alias("winner_user_id"),
        )
        self.node_ids = (
            pl.concat([pairs["losers"], pairs["winners"]]).unique().sort().to_list()
        )
        self.node_to_idx = {node: i for i, node in enumerate(self.node_ids)}
        nodes = np.asarray(self.node_ids)
        self.edge_rows = np.searchsorted(nodes, self.edges["loser_user_id"].to_numpy())
        self.edge_cols = np.searchsorted(nodes, self.edges["winner_user_id"].to_numpy())

        # Each directed edge owns a contiguous slice of matchup indices.
        counts = pairs["matchup_index"].list.len().to_numpy().astype(np.intp)
        self._starts = np.cumsum(counts) - counts
        self._matchup_indices = pairs["matchup_index"].explode().to_numpy()

        # A matchup's games share one tournament, so their weights are summed
        # once here and scaled by that tournament's strength in each iteration.
        totals = games.group_by(_MATCHUP).agg(pl.col("weight").sum())
        ordered = (
            matchups.select(*_MATCHUP, "matchup_index")
            .join(totals, on=_MATCHUP, how="left")
            .sort("matchup_index")
        )
        self._matchup_weight = ordered["weight"].to_numpy()
        self.tournament_ids, self._matchup_tournament = np.unique(
            ordered["tournament_id"].to_numpy(), return_inverse=True
        )

        # Node position of each tournament's players; -1 marks a player who has
        # no edge and therefore no score.
        self.participant_index = {
            tournament: np.fromiter(
                (self.node_to_idx.get(player, -1) for player in players),
                dtype=np.intp,
                count=len(players),
            )
            for tournament, players in self.participants.items()
        }

    def edge_weights(self, tournament_factor: np.ndarray) -> np.ndarray:
        """Weight of every edge after scaling each matchup by its tournament.

        ``tournament_factor`` holds one multiplier per entry of
        ``tournament_ids``; the result is aligned with ``edges``.
        """
        weights = self._matchup_weight * tournament_factor[self._matchup_tournament]
        # Summing into the fixed edge set keeps even zero-weight opponents.
        return np.add.reduceat(weights[self._matchup_indices], self._starts)

    @cached_property
    def _adjacency_layout(self) -> csr_matrix:
        # Each directed pair occurs once. Store its position in ``edges`` as
        # the sparse value so later ticks only gather the new weights.
        size = len(self.node_ids)
        positions = np.arange(len(self.edge_rows), dtype=np.intp)
        return csr_matrix(
            (positions, (self.edge_rows, self.edge_cols)), shape=(size, size)
        )

    def adjacency(self, normalized_weights: np.ndarray) -> csr_matrix:
        """Build this tick's adjacency using the fixed directed matchup pattern."""
        layout = self._adjacency_layout
        return csr_matrix(
            (normalized_weights[layout.data], layout.indices, layout.indptr),
            shape=layout.shape,
        )
