import numpy as np
import polars as pl
from polars.testing import assert_frame_equal
from scipy.sparse import coo_matrix

from loopr.algorithms._tick_matchups import TournamentMatchups
from loopr.core.preparation import (
    participants_by_tournament,
    prepare_row_edge_inputs,
    prepare_weighted_matches,
)
from loopr.schema import prepare_rank_inputs


def test_cached_matchups_match_per_game_edges_when_weights_change():
    # The same group ID and match ID can refer to different players in another event.
    now = 1_700_000_000
    games = pl.DataFrame(
        {
            "event_id": [10, 10, 10, 20, 20, 30],
            "match_id": [1, 2, 3, 1, 2, 1],
            "winner_id": [1, 1, 2, 1, 1, 1],
            "loser_id": [2, 2, 1, 2, 2, 2],
            "completed_at": [now, now - 86400, now, now, None, now],
            "walkover": [False, False, False, False, False, True],
        }
    )
    rosters = pl.DataFrame(
        [
            (10, 1, 7), (10, 1, 8), (10, 2, 9),
            (20, 1, 7), (20, 1, 11), (20, 2, 9), (20, 2, 12),
            (30, 1, 13), (30, 2, 14),
        ],
        orient="row",
        schema=["event_id", "group_id", "entity_id"],
    )
    inputs = prepare_rank_inputs(games, rosters)
    cached = None
    sort_by = ["loser_user_id", "winner_user_id"]
    for strengths in ({10: 1.4, 20: 0.0}, {20: 0.8}):
        args = (strengths, now, 0.01, 0.75)
        weighted = prepare_weighted_matches(
            inputs.matches, *args, legacy_timestamp_fill_after_influence=True
        ).matches
        if cached is None:
            cached = TournamentMatchups(weighted, inputs.participants)
        reference = prepare_row_edge_inputs(inputs.matches, inputs.participants, *args)
        assert cached.node_ids == reference.node_ids
        assert cached.participants == participants_by_tournament(reference.matches)
        # Input row order is independent of the order in which the cache was built.
        actual = cached.weighted_edges(weighted.reverse())
        assert_frame_equal(actual.sort(sort_by), reference.edges.sort(sort_by))

        # Build the reference from independent player IDs, ignoring table order.
        ref_rows = reference.edges.rows(named=True)
        expected = coo_matrix(
            (
                [row["weight_sum"] for row in ref_rows],
                (
                    [reference.node_ids.index(row["loser_user_id"]) for row in ref_rows],
                    [reference.node_ids.index(row["winner_user_id"]) for row in ref_rows],
                ),
            ),
            shape=(len(reference.node_ids), len(reference.node_ids)),
        ).tocsr()
        adjacency = cached.adjacency(actual["weight_sum"].to_numpy())
        np.testing.assert_allclose(adjacency.toarray(), expected.toarray())
        assert adjacency.nnz == expected.nnz
        # Reweighting the current tick must never overwrite a previous matrix.
        np.testing.assert_allclose(
            cached.adjacency(-actual["weight_sum"].to_numpy()).toarray(),
            -expected.toarray(),
        )
        np.testing.assert_allclose(adjacency.toarray(), expected.toarray())
        if strengths.get(20) == 0:
            zero_edges = actual.filter(pl.col("loser_user_id") == 12)
            assert zero_edges.height == 2
            assert zero_edges["weight_sum"].to_list() == [0.0, 0.0]
