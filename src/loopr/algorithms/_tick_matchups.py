"""Fixed roster membership for the tournament-strength iterations of one fit."""

import numpy as np
import polars as pl

from loopr.core.preparation import (
    _assign_match_rosters,
    group_team_members,
    participants_by_tournament,
)

_MATCHUP = ["tournament_id", "winner_team_id", "loser_team_id"]


class TournamentMatchups:
    """Map weighted games to player edges through their registered team matchups."""

    def __init__(self, games: pl.DataFrame, participants: pl.DataFrame) -> None:
        # Tick-Tock uses the registered rosters of the teams in each event.
        # Keep a real match ID for roster validation and one index per direction.
        matchups = games.unique(subset=_MATCHUP).with_row_index("matchup_index")
        self._keys = matchups.select(*_MATCHUP, "matchup_index")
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
        self._edges = pairs.select(
            pl.col("losers").alias("loser_user_id"),
            pl.col("winners").alias("winner_user_id"),
        )
        self.node_ids = (
            pl.concat([pairs["losers"], pairs["winners"]]).unique().sort().to_list()
        )
        self.node_to_idx = {node: i for i, node in enumerate(self.node_ids)}

        # Each directed edge owns a contiguous slice of matchup indices.
        counts = pairs["matchup_index"].list.len().to_numpy().astype(np.intp)
        self._starts = np.cumsum(counts) - counts
        self._matchup_indices = pairs["matchup_index"].explode().to_numpy()

    def weighted_edges(self, games: pl.DataFrame) -> pl.DataFrame:
        totals = games.group_by(_MATCHUP).agg(pl.col("weight").sum())
        weights = (
            self._keys.join(totals, on=_MATCHUP, how="left")
            .sort("matchup_index")["weight"]
            .to_numpy()
        )
        # Summing into the original edge set keeps even zero-weight opponents.
        edge_weights = np.add.reduceat(weights[self._matchup_indices], self._starts)
        return self._edges.with_columns(pl.Series("weight_sum", edge_weights))
