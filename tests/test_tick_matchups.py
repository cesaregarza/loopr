import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal
from scipy.sparse import coo_matrix

from loopr.algorithms import TickTockEngine
from loopr.algorithms._tick_matchups import TournamentMatchups
from loopr.core import (
    PageRankConfig,
    TickTockConfig,
    VolumeInverseTeleport,
    WinsProportional,
    compute_denominators,
    edges_to_triplets,
    normalize_edges,
    pagerank_sparse,
)
from loopr.core.preparation import (
    participants_by_tournament,
    prepare_row_edge_inputs,
    prepare_weighted_matches,
)
from loopr.schema import prepare_rank_inputs

NOW = 1_700_000_000
EDGE = ["loser_user_id", "winner_user_id"]


def _results() -> tuple[pl.DataFrame, pl.DataFrame]:
    # The same group ID and match ID can refer to different players in another event.
    games = pl.DataFrame(
        {
            "event_id": [10, 10, 10, 20, 20, 30, 40],
            "match_id": [1, 2, 3, 1, 2, 1, 1],
            "winner_id": [1, 1, 2, 1, 1, 1, 1],
            "loser_id": [2, 2, 1, 2, 2, 2, 2],
            "completed_at": [NOW, NOW - 86400, NOW, NOW, None, NOW, NOW],
            "walkover": [False, False, False, False, False, True, False],
        }
    )
    # Event 40's losing roster has no known player, so its winner gets no edge.
    rosters = pl.DataFrame(
        [
            (10, 1, 7), (10, 1, 8), (10, 2, 9),
            (20, 1, 7), (20, 1, 11), (20, 2, 9), (20, 2, 12),
            (30, 1, 13), (30, 2, 14),
            (40, 1, 15), (40, 2, None),
        ],
        orient="row",
        schema=["event_id", "group_id", "entity_id"],
    )
    return games, rosters


def test_cached_matchups_match_per_game_edges_when_strengths_change():
    games, rosters = _results()
    inputs = prepare_rank_inputs(games, rosters)
    decay_rate, beta = 0.01, 0.75
    starting = {10: 1.4, 20: 0.0}
    # Built once, as the engine does: a zero exponent keeps every strength,
    # including the zero, out of the stored weights.
    decayed = prepare_weighted_matches(
        inputs.matches,
        starting,
        NOW,
        decay_rate,
        0.0,
        legacy_timestamp_fill_after_influence=True,
    ).matches
    # Input row order is independent of the order of the per-game reference.
    cached = TournamentMatchups(decayed.reverse(), inputs.participants)
    assert cached.participant_index[40].tolist() == [-1]

    for strengths in (starting, {20: 0.8}):
        reference = prepare_row_edge_inputs(
            inputs.matches, inputs.participants, strengths, NOW, decay_rate, beta
        )
        assert cached.node_ids == reference.node_ids
        assert cached.participants == participants_by_tournament(reference.matches)
        for tournament, players in cached.participants.items():
            index = cached.participant_index[tournament].tolist()
            assert [cached.node_ids[i] if i >= 0 else None for i in index] == [
                player if player in reference.node_ids else None for player in players
            ]

        factor = np.array(
            [strengths.get(int(t), 1.0) ** beta for t in cached.tournament_ids]
        )
        weights = cached.edge_weights(factor)
        actual = cached.edges.with_columns(pl.Series("weight_sum", weights)).sort(EDGE)
        expected_edges = reference.edges.sort(EDGE)
        assert_frame_equal(actual.select(EDGE), expected_edges.select(EDGE))
        np.testing.assert_allclose(
            actual["weight_sum"], expected_edges["weight_sum"], rtol=1e-12, atol=0
        )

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
        adjacency = cached.adjacency(weights)
        np.testing.assert_allclose(adjacency.toarray(), expected.toarray())
        assert adjacency.nnz == expected.nnz
        # Reweighting the current tick must never overwrite a previous matrix.
        np.testing.assert_allclose(
            cached.adjacency(-weights).toarray(), -expected.toarray()
        )
        np.testing.assert_allclose(adjacency.toarray(), expected.toarray())
        if strengths.get(20) == 0:
            zero_edges = actual.filter(pl.col("loser_user_id") == 12)
            assert zero_edges.height == 2
            assert zero_edges["weight_sum"].to_list() == [0.0, 0.0]


def test_one_tick_matches_the_per_game_edge_pipeline():
    games, rosters = _results()
    inputs = prepare_rank_inputs(games, rosters)
    strengths = {10: 1.4, 20: 0.6}
    config = TickTockConfig(max_ticks=1)
    engine = TickTockEngine(config, now_ts=NOW)
    engine.rank_entities(games, rosters, initial_influence=strengths)
    result = engine.last_result

    reference = prepare_row_edge_inputs(
        inputs.matches,
        inputs.participants,
        strengths,
        NOW,
        config.decay.decay_rate,
        config.engine.beta,
    )
    denominators = compute_denominators(
        reference.edges,
        WinsProportional(
            gamma=config.engine.gamma, cap_ratio=config.engine.cap_ratio
        ),
    )
    normalized = normalize_edges(reference.edges, denominators)
    scores = pagerank_sparse(
        *edges_to_triplets(
            normalized, reference.node_to_idx, *EDGE, "normalized_weight"
        ),
        len(reference.node_ids),
        VolumeInverseTeleport()(reference.node_ids, reference.edges, EDGE[0]),
        PageRankConfig(
            alpha=config.pagerank.alpha,
            tol=config.pagerank.tol,
            max_iter=config.pagerank.max_iter,
        ),
    )

    assert result.ids == reference.node_ids
    np.testing.assert_allclose(result.scores, scores, rtol=1e-12, atol=0)
    assert result.denominators.schema == denominators.schema
    assert result.denominators[EDGE[0]].to_list() == denominators[EDGE[0]].to_list()
    for column in ("loss_weights", "win_weights", "denom", "lambda"):
        np.testing.assert_allclose(
            result.denominators[column], denominators[column], rtol=1e-12, atol=0
        )

    # A participant without a score counts at the low-score prior.
    prior = float(np.quantile(scores, 0.05))
    score_of = dict(zip(reference.node_ids, scores))
    raw = {
        tournament: np.mean([score_of.get(player, prior) for player in players])
        for tournament, players in participants_by_tournament(
            reference.matches
        ).items()
    }
    assert 15 in participants_by_tournament(reference.matches)[40]
    mean = np.mean(list(raw.values()))
    assert engine.tournament_influence == pytest.approx(
        {tournament: value / mean for tournament, value in raw.items()}, rel=1e-12
    )


def test_second_tick_matches_a_fit_seeded_with_first_tick_strengths():
    games, rosters = _results()

    def fit(max_ticks: int, initial_influence: dict | None = None) -> TickTockEngine:
        engine = TickTockEngine(TickTockConfig(max_ticks=max_ticks), now_ts=NOW)
        engine.rank_entities(games, rosters, initial_influence=initial_influence)
        return engine

    first = fit(1)
    seeded = fit(1, first.tournament_influence)
    both = fit(2)

    # The strengths must still be moving, or the second tick proves nothing.
    assert not first.last_result.converged
    assert both.last_result.iterations == 2
    np.testing.assert_allclose(
        both.last_result.scores, seeded.last_result.scores, rtol=1e-12, atol=0
    )
    assert both.tournament_influence == pytest.approx(
        seeded.tournament_influence, rel=1e-12
    )
