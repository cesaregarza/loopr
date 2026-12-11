"""Independent checks of the graph updated by a single match removal."""

import numpy as np
import polars as pl
import pytest
from scipy.sparse import csc_matrix

from loopr import ExposureLogOddsConfig, LOOPREngine
from loopr.analysis.loo_analyzer import loo_update_graph_exact
from loopr.core import PageRankConfig


@pytest.mark.parametrize(
    "results,entity",
    [
        # Player 3 did not play the removed match but is connected to its loser.
        ([(1, 2), (2, 3), (3, 4), (4, 1), (2, 4), (3, 1), (1, 2)], 3),
        # Players 1 and 4 are respectively unbeaten and winless.
        ([(2, 3), (1, 2), (3, 4), (1, 4), (3, 2), (2, 4), (1, 3)], 2),
    ],
    ids=["indirect-opponent", "preexisting-dangling-columns"],
)
def test_public_match_impact_matches_deleting_the_row(results, entity):
    winners, losers = zip(*results)
    matches = pl.DataFrame({
        "event_id": [1] * len(results),
        "match_id": list(range(len(results))),
        "winner_id": winners,
        "loser_id": losers,
    })
    participants = pl.DataFrame({
        "event_id": [1] * 4, "group_id": [1, 2, 3, 4], "entity_id": [1, 2, 3, 4]
    })
    config = ExposureLogOddsConfig(
        use_tick_tock_active=False, fixed_lambda=0.02,
        pagerank=PageRankConfig(tol=1e-13, max_iter=1000),
    )
    engine = LOOPREngine(config=config, now_ts=1_700_000_000)
    before = engine.rank_entities(matches, participants)
    impact = engine.analyze_match_impact(match_id=0, entity_id=entity)
    refit = LOOPREngine(config=config, now_ts=1_700_000_000)
    after = refit.rank_entities(matches.filter(pl.col("match_id") != 0), participants)
    original_score = before.filter(pl.col("entity_id") == entity)["score"].item()
    expected = after.filter(pl.col("entity_id") == entity).row(0, named=True)
    assert abs(expected["score"] - original_score) > 1e-3
    assert impact["new"]["score"] == pytest.approx(expected["score"], abs=1e-10)
    assert impact["new"]["s_win"] == pytest.approx(expected["win_pr"], abs=1e-11)
    assert impact["new"]["s_loss"] == pytest.approx(expected["loss_pr"], abs=1e-11)

    analyzer = engine.get_loo_analyzer()
    fast = analyzer.impact_of_match_on_entity_variant(0, entity, variant="warm_start_4")
    assert fast["internals"]["approx_steps"] == 4
    for measured, reference, bound in (
        ("s_win", "win_pr", "win_pr_l1_bound"),
        ("s_loss", "loss_pr", "loss_pr_l1_bound"),
    ):
        assert abs(fast["new"][measured] - expected[reference]) <= fast["internals"][bound] + 1e-12
    if entity in results[0]:
        batch = analyzer.analyze_entity_matches_variant(entity, variant="warm_start_4", parallel=False)
        matched = batch.filter(pl.col("match_id") == 0)["score_delta"].item()
        assert matched == pytest.approx(fast["delta"]["score"], abs=1e-13)


def stochastic(raw, rho):
    columns = raw.sum(axis=0)
    normalized = np.broadcast_to(rho[:, None], raw.shape).copy()
    return np.divide(raw, columns, out=normalized, where=columns > 0)


def dense_rank(transition, rho, alpha):
    return np.linalg.solve(np.eye(len(rho)) - alpha * transition, (1 - alpha) * rho)


@pytest.mark.parametrize("alpha", [0.0, 0.85, 0.97])
@pytest.mark.parametrize("update_prior", [False, True])
@pytest.mark.parametrize("strategy", ["exact", "power"])
def test_removal_matches_independent_dense_calculation(alpha, update_prior, strategy):
    # 0 and 4 start dangling. Removing the match empties column 1, and removes
    # part of column 2. Column 3 keeps its original edges.
    raw = np.array([[0, 1, 1, 0, 0], [0, 0, 0, 2, 0], [0, 0, 0, 0, 0],
                    [0, 1, 1, 0, 0], [0, 0, 3, 0, 0]], dtype=float)
    rows, cols = np.array([0, 3, 0, 3]), np.array([1, 1, 2, 2])
    weights = np.ones(4)
    rho = np.array([0.21, 0.19, 0.24, 0.16, 0.20])
    delta = np.array([-0.04, -0.04, -0.04, -0.04, 0]) if update_prior else None
    new_rho = rho if delta is None else (rho + delta) / np.sum(rho + delta)
    baseline = stochastic(raw, rho)
    old = dense_rank(baseline, rho, alpha)
    updated = raw.copy()
    np.subtract.at(updated, (rows, cols), weights)
    rebuilt = stochastic(updated, new_rho)
    expected = dense_rank(rebuilt, new_rho, alpha)

    def forbidden_solve(rhs):
        pytest.fail("warm-start iteration unexpectedly used the baseline resolvent")

    actual, info = loo_update_graph_exact(
        csc_matrix(baseline), old, rho, alpha, raw.sum(axis=0), rows, cols, weights,
        delta_rho_vec=delta, tol=1e-14, max_iter=2000,
        solve_strategy=strategy, approx_steps=4,
        R_solve=forbidden_solve if strategy == "power" else None,
    )
    if strategy == "power":
        assert np.linalg.norm(actual - expected, 1) <= info["rank_l1_bound"] + 1e-13
        expected = old.copy()
        for _ in range(4):
            expected = alpha * (rebuilt @ expected) + (1 - alpha) * new_rho
        assert actual.sum() == pytest.approx(1.0)
        assert np.all(actual >= 0)
    np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=0)
    np.testing.assert_allclose(info["rho_new"], new_rho)


@pytest.mark.parametrize("include_teleport", [False, True])
@pytest.mark.parametrize("remaining", [
    [(0, 1), (2, 1), (3, 2), (1, 3), (0, 3), (2, 3), (3, 0), (1, 0)],
    [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3)],
], ids=["cycle", "unbeaten-and-winless"])
def test_exact_score_after_removing_only_appearance(remaining, include_teleport):
    # The fitted node set is fixed. Player 4 has no incoming edges from an
    # observed match after removal and retains only the exposure prior floor.
    results = [(4, 1), *remaining]
    winners, losers = np.array(results).T
    matches = pl.DataFrame({
        "event_id": [1] * len(results), "match_id": range(len(results)),
        "winner_id": winners, "loser_id": losers,
    })
    participants = pl.DataFrame({
        "event_id": [1] * 5, "group_id": range(5), "entity_id": range(5),
    })
    config = ExposureLogOddsConfig(
        use_tick_tock_active=False, fixed_lambda=0.02,
        pagerank=PageRankConfig(alpha=0.85, tol=1e-13, max_iter=1000),
    )
    engine = LOOPREngine(config=config, now_ts=1_700_000_000)
    engine.rank_entities(matches, participants)
    impact = engine.analyze_match_impact(0, 4, include_teleport=include_teleport)

    kept = np.array(remaining)
    raw = np.zeros((5, 5))
    np.add.at(raw, tuple(kept.T), 1.0)
    exposures = kept.ravel() if include_teleport else np.array(results).ravel()
    rho = np.bincount(exposures, minlength=5) + 1e-12
    rho /= rho.sum()
    win = dense_rank(stochastic(raw, rho), rho, 0.85)
    loss = dense_rank(stochastic(raw.T, rho), rho, 0.85)
    expected = np.log((win[4] + 0.02 * rho[4]) / (loss[4] + 0.02 * rho[4]))
    assert impact["new"]["score"] == pytest.approx(expected, abs=2e-11)
    assert impact["new"]["s_win"] == pytest.approx(win[4], abs=1e-15)
    assert impact["new"]["s_loss"] == pytest.approx(loss[4], abs=1e-15)
