import numpy as np
import polars as pl
import pytest
from scipy.sparse import csc_matrix

from loopr import ExposureLogOddsConfig, LOOPREngine
from loopr.analysis._adaptive_loo import _residual_certificate, adaptive_pagerank
from loopr.analysis.loo_analyzer import _without_dangling_fill
from loopr.core import PageRankConfig
from loopr.example_data import build_quickstart_frames


def stochastic(raw, rho):
    totals = raw.sum(axis=0)
    return np.divide(
        raw,
        totals,
        where=totals > 0,
        out=np.broadcast_to(rho[:, None], raw.shape).copy(),
    )


@pytest.mark.parametrize("alpha", [0.0, 0.85, 0.97])
def test_residual_bounds_against_dense_fixed_points(alpha):
    rng = np.random.default_rng(782)
    for n in (3, 9, 23):
        rho = rng.lognormal(0, 2.0, n)
        rho /= rho.sum()
        raw = rng.uniform(0, 2, (n, n))
        raw[raw < 1.3] = 0
        raw[:, 0] = 0
        transition = stochastic(raw, rho)
        restart = (1 - alpha) * rho
        exact = np.linalg.solve(np.eye(n) - alpha * transition, restart)
        current = rng.uniform(-0.01, 0.2, n)
        for _ in range(8):
            updated = alpha * (transition @ current) + restart
            for k in range(n):
                rank_bound, score_bound = _residual_certificate(
                    updated,
                    updated - current,
                    alpha,
                    restart,
                    rho,
                    (k, 0.02, 1e-3),
                    1e-13,
                )
                actual = np.log(
                    (max(updated[k], 0.5 * restart[k]) + 0.02 * rho[k])
                    / (exact[k] + 0.02 * rho[k])
                )
                assert np.linalg.norm(updated - exact, 1) <= rank_bound + 1e-12
                assert abs(actual) <= score_bound + 1e-12
            current = updated


@pytest.mark.parametrize("update_prior", [False, True])
def test_deleted_transition_with_duplicate_triplets_and_dangling_columns(update_prior):
    raw = np.array(
        [[0, 2, 1, 0], [0, 0, 0, 2], [0, 1, 2, 0], [0, 0, 2, 0]], dtype=float
    )
    rows, cols = np.array([0, 0, 2, 0]), np.array([1, 1, 1, 2])
    weights = np.ones(4)
    rho = np.array([0.3, 0.2, 0.35, 0.15])
    new_rho = np.array([0.18, 0.35, 0.37, 0.1]) if update_prior else rho
    baseline = stochastic(raw, rho)
    original = np.linalg.solve(np.eye(4) - 0.85 * baseline, 0.15 * rho)
    updated = raw.copy()
    np.subtract.at(updated, (rows, cols), weights)
    exact = np.linalg.solve(
        np.eye(4) - 0.85 * stochastic(updated, new_rho), 0.15 * new_rho
    )
    filled = csc_matrix(baseline)
    unfilled = _without_dangling_fill(filled, raw.sum(0))
    assert unfilled.nnz == filled.nnz - 4
    for k in range(4):
        args = (original, new_rho, 0.85, raw.sum(0), rows, cols, weights)
        rank, info = adaptive_pagerank(filled, *args, (k, 0.02, 1.0), 8, 1e-12)
        # The fill of an already-dangling column is multiplied by zero, so
        # leaving it out must not change a single bit.
        lean_rank, lean_info = adaptive_pagerank(
            unfilled, *args, (k, 0.02, 1.0), 8, 1e-12
        )
        assert np.array_equal(rank, lean_rank)
        assert info == lean_info
        assert np.linalg.norm(rank - exact, 1) <= info["rank_l1_bound"] + 1e-13
        diff = abs(
            np.log((rank[k] + 0.02 * new_rho[k]) / (exact[k] + 0.02 * new_rho[k]))
        )
        assert diff <= info["log_error_bound"] + 1e-13
        assert info["k"] == 2


@pytest.fixture
def example():
    data = build_quickstart_frames()
    config = ExposureLogOddsConfig(
        use_tick_tock_active=False,
        fixed_lambda=0.02,
        pagerank=PageRankConfig(tol=1e-13, max_iter=1000),
    )
    engine = LOOPREngine(config=config, now_ts=1_703_520_800)
    engine.rank_entities(
        data["matches"], data["participants"], appearances=data["appearances"]
    )
    return engine


@pytest.mark.parametrize("teleport", [True, False])
def test_public_adaptive_accuracy_and_exact_fallback(example, teleport):
    exact = example.analyze_match_impact(1, 1, include_teleport=teleport)
    assert "score_error_bound" not in exact["internals"]
    for tolerance in (1.0, 0.001, 1e-16):
        result = example.analyze_match_impact(
            1, 1, include_teleport=teleport, score_tolerance=tolerance
        )
        info = result["internals"]
        error = abs(result["delta"]["score"] - exact["delta"]["score"])
        assert error <= tolerance + 2e-12
        if info["score_error_bound"] is not None:
            assert error <= info["score_error_bound"] + 2e-12
        if tolerance == 1:
            assert not (info["win_exact"] or info["loss_exact"])
        if tolerance == 1e-16:
            assert info["win_exact"] and info["loss_exact"]
    assert not example.analyze_match_impact(-1, 1, score_tolerance=0.001)["ok"]


def test_adaptive_after_last_appearance_uses_stationary_inflow():
    matches = pl.DataFrame(
        {
            "event_id": [1, 1, 1],
            "match_id": [1, 2, 3],
            "winner_id": [4, 1, 2],
            "loser_id": [2, 2, 1],
        }
    )
    participants = pl.DataFrame(
        {"event_id": [1, 1, 1], "group_id": [1, 2, 4], "entity_id": [1, 2, 4]}
    )
    engine = LOOPREngine(now_ts=1_700_000_000)
    engine.rank_entities(matches, participants)
    a = engine.analyze_match_impact(1, 4, score_tolerance=0.001)
    b = engine.analyze_match_impact(1, 4)
    assert a["new"] == b["new"]
    assert a["internals"]["win_steps"] == a["internals"]["loss_steps"] == 0


def test_adaptive_queries_match_the_filled_transition_exactly():
    # Player 4 never loses and player 3 never wins, so each graph has a column
    # that is dangling before any removal. Removing match 3 empties another.
    matches = pl.DataFrame(
        {
            "event_id": [1, 1, 1, 1, 1],
            "match_id": [1, 2, 3, 4, 5],
            "winner_id": [4, 1, 2, 1, 2],
            "loser_id": [2, 2, 1, 3, 3],
        }
    )
    participants = pl.DataFrame(
        {"event_id": [1] * 4, "group_id": [1, 2, 3, 4], "entity_id": [1, 2, 3, 4]}
    )
    engine = LOOPREngine(now_ts=1_700_000_000)
    engine.rank_entities(matches, participants)
    engine.prepare_loo_analyzer(defer_solvers=True)
    analyzer = engine.get_loo_analyzer()

    lean = analyzer._adaptive_matrices
    for matrix, filled, totals in zip(
        lean, (analyzer.A_win, analyzer.A_loss), (analyzer.T_win, analyzer.T_loss)
    ):
        assert (totals == 0).any() and (totals > 0).any()
        expected = filled.toarray()
        expected[:, totals == 0] = 0.0
        assert np.array_equal(matrix.toarray(), expected)
        assert matrix.nnz < filled.nnz

    def query_all() -> list[dict]:
        return [
            engine.analyze_match_impact(
                match, entity, include_teleport=teleport, score_tolerance=tolerance
            )
            for match in range(1, 6)
            for entity in range(1, 5)
            for teleport in (True, False)
            for tolerance in (1e-2, 1e-6)
        ]

    lean_results = query_all()
    # Swap in the filled transitions that adaptive queries used to multiply.
    analyzer.__dict__["_adaptive_matrices"] = (
        analyzer.A_win.tocsr(),
        analyzer.A_loss.tocsr(),
    )
    assert query_all() == lean_results
    iterated = [
        result["internals"]
        for result in lean_results
        if not (result["internals"]["win_exact"] or result["internals"]["loss_exact"])
    ]
    assert any(info["win_steps"] and info["loss_steps"] for info in iterated)
    assert any(info["k_win_columns"] for info in iterated)


@pytest.mark.parametrize("invalid", [0.0, -1.0, np.nan, np.inf])
def test_invalid_public_tolerance(example, invalid):
    with pytest.raises(ValueError, match="score_tolerance"):
        example.analyze_match_impact(1, 1, score_tolerance=invalid)


def test_certified_queries_defer_factorization_until_needed(monkeypatch, example):
    from loopr.analysis import loo_analyzer

    original = loo_analyzer.spla.splu
    factorizations = []

    def count(matrix):
        factorizations.append(matrix.shape)
        return original(matrix)

    monkeypatch.setattr(loo_analyzer.spla, "splu", count)
    result = example.analyze_match_impact(1, 1, score_tolerance=1.0)
    assert result["internals"]["score_error_bound"] is not None
    assert factorizations == []
    example.prepare_loo_analyzer()
    assert len(factorizations) == 2
    example.analyze_match_impact(1, 1)
    example.prepare_loo_analyzer()
    assert len(factorizations) == 2


def test_refitting_replaces_cached_match_impacts(example):
    example.analyze_match_impact(1, 1, score_tolerance=1.0)
    data = build_quickstart_frames()
    matches = data["matches"].filter(pl.col("match_id") != 1)
    example.rank_entities(
        matches, data["participants"], appearances=data["appearances"]
    )
    assert not example.analyze_match_impact(1, 1)["ok"]
    example.rank_entities(matches.head(0), data["participants"])
    with pytest.raises(ValueError, match="rank_entities"):
        example.analyze_match_impact(2, 1, score_tolerance=1.0)


def test_deferred_factorization_is_retryable_and_shared_across_threads(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from loopr.analysis import loo_analyzer

    matrix = csc_matrix(np.eye(4))
    backend = loo_analyzer.LinearSolveBackend(matrix, 0.5, defer=True)
    original = loo_analyzer.spla.splu
    calls = []

    def fail_once(mat):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("injected factorization failure")
        return original(mat)

    monkeypatch.setattr(loo_analyzer.spla, "splu", fail_once)
    with pytest.raises(RuntimeError, match="injected"):
        backend.solve(np.ones(4))
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(backend.solve, [np.ones(4)] * 12))
    assert len(calls) == 2
    np.testing.assert_allclose(results, np.full((12, 4), 2.0))


def test_adaptive_tolerance_requires_log_scores():
    frames = build_quickstart_frames()
    engine = LOOPREngine(
        config=ExposureLogOddsConfig(apply_log_transform=False), now_ts=1703520800
    )
    engine.rank_entities(
        frames["matches"], frames["participants"], appearances=frames["appearances"]
    )
    with pytest.raises(ValueError, match="log-transformed"):
        engine.analyze_match_impact(1, 1, score_tolerance=0.001)
