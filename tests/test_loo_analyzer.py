from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from loopr import ExposureLogOddsConfig, LOOPREngine
from loopr.analysis.loo_analyzer import (
    CachedMatch,
    EntityMatchRef,
    LOOAnalyzer,
    delta_rho_for_match,
    exposures_for_match,
)
from loopr.example_data import build_quickstart_frames


def _match_count_for_entity(matches_df: pl.DataFrame, entity_id: int) -> int:
    count = 0
    for row in matches_df.iter_rows(named=True):
        winners = row.get("winners", []) or []
        losers = row.get("losers", []) or []
        if entity_id in winners or entity_id in losers:
            count += 1
    return count


def test_compact_cache_reconstructs_triplets_and_teleport(
    single_match_neutral_tables,
):
    engine = LOOPREngine()
    engine.rank_entities(
        single_match_neutral_tables["matches"],
        single_match_neutral_tables["participants"],
        appearances=single_match_neutral_tables["appearances"],
    )
    engine.prepare_loo_analyzer()
    analyzer = engine.get_loo_analyzer()

    assert isinstance(analyzer._match_cache[1][999], CachedMatch)

    expected_rows_w, expected_cols_w, expected_wts_w = exposures_for_match(
        1, analyzer.matches_df, analyzer.players_df, analyzer.node_to_idx, "win"
    )
    actual_rows_w, actual_cols_w, actual_wts_w = analyzer.exposures_for_match(
        1, "win"
    )
    np.testing.assert_array_equal(actual_rows_w, expected_rows_w)
    np.testing.assert_array_equal(actual_cols_w, expected_cols_w)
    np.testing.assert_allclose(actual_wts_w, expected_wts_w)

    expected_rows_l, expected_cols_l, expected_wts_l = exposures_for_match(
        1, analyzer.matches_df, analyzer.players_df, analyzer.node_to_idx, "loss"
    )
    actual_rows_l, actual_cols_l, actual_wts_l = analyzer.exposures_for_match(
        1, "loss"
    )
    np.testing.assert_array_equal(actual_rows_l, expected_rows_l)
    np.testing.assert_array_equal(actual_cols_l, expected_cols_l)
    np.testing.assert_allclose(actual_wts_l, expected_wts_l)

    expected_delta = delta_rho_for_match(
        1,
        analyzer.matches_df,
        analyzer.players_df,
        analyzer.node_to_idx,
        analyzer._total_exposure,
    )
    actual_delta = analyzer.delta_rho_for_match(1)
    np.testing.assert_allclose(actual_delta, expected_delta)


def test_entity_match_index_matches_resolved_match_involvement(
    multi_event_neutral_tables,
):
    engine = LOOPREngine()
    engine.rank_entities(
        multi_event_neutral_tables["matches"],
        multi_event_neutral_tables["participants"],
    )
    engine.prepare_loo_analyzer()
    analyzer = engine.get_loo_analyzer()

    for entity_id in [1, 5, 9]:
        expected = _match_count_for_entity(analyzer.matches_df, entity_id)
        actual = len(analyzer._entity_match_index.get(entity_id, ()))
        assert actual == expected


def test_analyze_entity_matches_limit_none_skips_flux_prefilter(
    multi_event_neutral_tables, monkeypatch
):
    engine = LOOPREngine()
    engine.rank_entities(
        multi_event_neutral_tables["matches"],
        multi_event_neutral_tables["participants"],
    )
    engine.prepare_loo_analyzer()
    analyzer = engine.get_loo_analyzer()

    calls = 0

    def _counting_flux(
        match_id: int, entity_id: int, *, use_numba: bool = False
    ) -> float:
        nonlocal calls
        calls += 1
        return 0.0

    def _stub_impact(
        match_id: int,
        entity_id: int,
        *,
        event_id: int | None,
        include_teleport: bool,
        solve_strategy: str,
        combine_rhs: bool,
        approx_steps: int,
        use_numba: bool,
        tol: float,
        max_iter: int,
    ) -> dict[str, object]:
        return {
            "ok": True,
            "old": {"score": 1.0},
            "new": {"score": 1.0},
            "delta": {"score": 0.0, "s_win": 0.0, "s_loss": 0.0},
        }

    monkeypatch.setattr(analyzer, "_estimate_match_flux", _counting_flux)
    monkeypatch.setattr(analyzer, "_impact_of_match_on_entity_variant", _stub_impact)

    df = analyzer.analyze_entity_matches(
        entity_id=1,
        limit=None,
        use_flux_ranking=True,
        parallel=False,
    )

    assert df.height == 2
    assert calls == 0


def test_analyze_entity_matches_limited_rows_are_exact():
    frames = build_quickstart_frames()
    engine = LOOPREngine()
    engine.rank_entities(
        frames["matches"],
        frames["participants"],
        appearances=frames["appearances"],
    )
    engine.prepare_loo_analyzer()
    analyzer = engine.get_loo_analyzer()

    df = analyzer.analyze_entity_matches(
        entity_id=1,
        limit=3,
        use_flux_ranking=True,
        parallel=False,
    )

    assert df.height == 3

    for row in df.iter_rows(named=True):
        impact = analyzer.impact_of_match_on_entity(row["match_id"], entity_id=1)
        assert impact["ok"] is True
        assert row["old_score"] == impact["old"]["score"]
        assert row["new_score"] == impact["new"]["score"]
        assert row["score_delta"] == impact["delta"]["score"]
        assert row["win_pr_delta"] == impact["delta"]["s_win"]
        assert row["loss_pr_delta"] == impact["delta"]["s_loss"]


def test_exact_combined_matches_exact_separate_single_impact():
    frames = build_quickstart_frames()
    engine = LOOPREngine()
    engine.rank_entities(
        frames["matches"],
        frames["participants"],
        appearances=frames["appearances"],
    )
    engine.prepare_loo_analyzer()
    analyzer = engine.get_loo_analyzer()

    combined = analyzer.impact_of_match_on_entity_variant(
        1,
        entity_id=1,
        variant="exact_combined",
    )
    separate = analyzer.impact_of_match_on_entity_variant(
        1,
        entity_id=1,
        variant="exact_separate",
    )

    assert combined["ok"] is True
    assert separate["ok"] is True
    assert combined["new"]["score"] == separate["new"]["score"]
    assert combined["delta"]["score"] == separate["delta"]["score"]
    assert combined["delta"]["s_win"] == separate["delta"]["s_win"]
    assert combined["delta"]["s_loss"] == separate["delta"]["s_loss"]


def test_exact_combined_matches_exact_separate_batch_output():
    frames = build_quickstart_frames()
    engine = LOOPREngine()
    engine.rank_entities(
        frames["matches"],
        frames["participants"],
        appearances=frames["appearances"],
    )
    engine.prepare_loo_analyzer()
    analyzer = engine.get_loo_analyzer()

    combined = analyzer.analyze_entity_matches_variant(
        entity_id=1,
        variant="exact_combined",
        limit=5,
        parallel=False,
    )
    separate = analyzer.analyze_entity_matches_variant(
        entity_id=1,
        variant="exact_separate",
        limit=5,
        parallel=False,
    )

    assert combined.to_dicts() == separate.to_dicts()


def test_perturbation_variant_returns_ranked_impacts():
    frames = build_quickstart_frames()
    engine = LOOPREngine()
    engine.rank_entities(
        frames["matches"],
        frames["participants"],
        appearances=frames["appearances"],
    )
    engine.prepare_loo_analyzer()
    analyzer = engine.get_loo_analyzer()

    df = analyzer.analyze_entity_matches_variant(
        entity_id=1,
        variant="perturb_2",
        limit=5,
        parallel=False,
    )

    assert df.height == 5
    assert "match_id" in df.columns
    assert "score_delta" in df.columns


@pytest.fixture
def event_local_schedule():
    matches = pl.DataFrame({
        "event_id": [10, 20], "match_id": [7, 7],
        "winner_id": [1, 2], "loser_id": [2, 1],
        "completed_at": [1_700_000_000] * 2,
    })
    participants = pl.DataFrame({
        "event_id": [10, 10, 20, 20], "group_id": [1, 2, 1, 2],
        "entity_id": [1, 2, 1, 2],
    })
    return matches, participants


@pytest.mark.parametrize("reverse", [False, True])
def test_event_local_impacts_match_single_row_refits(event_local_schedule, reverse):
    matches, participants = event_local_schedule
    if reverse:
        matches = matches.reverse()
    config = ExposureLogOddsConfig(
        use_tick_tock_active=False, lambda_mode="fixed", fixed_lambda=0.01
    )
    engine = LOOPREngine(config=config, now_ts=1_700_000_000)
    rankings = engine.rank_entities(matches, participants)
    np.testing.assert_allclose(rankings["score"], 0.0, atol=1e-10)

    with pytest.raises(ValueError, match="specify event_id"):
        engine.analyze_match_impact(7, 1)
    assert not engine.analyze_match_impact(7, 1, event_id=30)["ok"]

    batch = engine.analyze_entity_matches(1)
    assert sorted(batch["event_id"]) == [10, 20]
    for event_id in [10, 20]:
        refit = LOOPREngine(config=config, now_ts=1_700_000_000)
        remaining = matches.filter(pl.col("event_id") != event_id)
        expected = refit.rank_entities(remaining, participants).filter(
            pl.col("entity_id") == 1
        )["score"].item()
        impact = engine.analyze_match_impact(7, 1, event_id=event_id)
        row = batch.filter(pl.col("event_id") == event_id).row(0, named=True)
        assert row["match_id"] == 7
        assert row["is_win"] == (event_id == 10)
        assert row["new_score"] == pytest.approx(expected, abs=1e-8)
        assert impact["new"]["score"] == pytest.approx(expected, abs=1e-8)


def test_loo_rejects_duplicate_match_within_event(event_local_schedule):
    matches, participants = event_local_schedule
    engine = LOOPREngine(now_ts=1_700_000_000)
    engine.rank_entities(matches.with_columns(pl.lit(10).alias("event_id")), participants)

    with pytest.raises(ValueError, match="Duplicate match_id 7 in event_id 10"):
        engine.prepare_loo_analyzer()


def test_adaptive_impact_selects_the_requested_event(event_local_schedule):
    matches, players = event_local_schedule
    engine = LOOPREngine(now_ts=1_700_000_000)
    engine.rank_entities(matches, players)
    with pytest.raises(ValueError, match="specify event_id"):
        engine.analyze_match_impact(7, 1, score_tolerance=1e-4)
    changes = []
    for event in (10, 20):
        exact = engine.analyze_match_impact(7, 1, event_id=event)
        adaptive = engine.analyze_match_impact(7, 1, event_id=event, score_tolerance=1e-4)
        changes.append(adaptive["delta"]["score"])
        assert abs(adaptive["new"]["score"] - exact["new"]["score"]) <= 1e-4
    assert changes[0] * changes[1] < 0


@pytest.mark.parametrize("teleport", [False, True])
def test_shared_match_impacts_solve_once_and_preserve_each_report(monkeypatch, teleport):
    from loopr.analysis import loo_analyzer as module

    # Removing match 7 isolates players 11 and 12. Player 30 did not appear in 7.
    matches = pl.DataFrame({
        "event_id": [1, 1, 1], "match_id": [7, 8, 9],
        "winner_id": [1, 2, 3], "loser_id": [2, 3, 2],
    })
    players = pl.DataFrame({
        "event_id": [1] * 4, "group_id": [1, 1, 2, 3], "entity_id": [11, 12, 20, 30],
    })
    engine = LOOPREngine(config=ExposureLogOddsConfig(use_tick_tock_active=False),
                         now_ts=1_700_000_000)
    engine.rank_entities(matches, players)
    ids = [12, 30, 11, 20, -1, 12]
    expected = [engine.analyze_match_impact(7, p, teleport) for p in ids]
    original = module.loo_update_graph_exact
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "loo_update_graph_exact", counted)
    assert engine.analyze_match_impacts(7, iter(ids), teleport) == expected
    assert len(calls) == 2
    assert engine.analyze_match_impacts(7, []) == []
    assert engine.analyze_match_impacts(7, [-1]) == [expected[4]]
    assert not engine.analyze_match_impacts(900, [11])[0]["ok"]
    assert len(calls) == 2


def test_shared_match_impacts_respect_event_and_refit(event_local_schedule):
    matches, players = event_local_schedule
    engine = LOOPREngine(config=ExposureLogOddsConfig(use_tick_tock_active=False),
                         now_ts=1_700_000_000)
    engine.rank_entities(matches, players)
    with pytest.raises(ValueError, match="specify event_id"):
        engine.analyze_match_impacts(7, [2, 1])
    reports = engine.analyze_match_impacts(7, [2, 1], event_id=10)
    expected = [engine.analyze_match_impact(7, p, event_id=10) for p in (2, 1)]
    assert reports == expected
    engine.rank_entities(matches.with_columns(winner_id=pl.col("loser_id"),
                                               loser_id=pl.col("winner_id")), players)
    revised = engine.analyze_match_impacts(7, [2, 1], event_id=10)
    assert revised[0]["delta"]["score"] == pytest.approx(-reports[0]["delta"]["score"])


@pytest.mark.parametrize("steps", [2, 4])
def test_shared_perturbation_matches_scalar_screening(event_local_schedule, steps):
    matches, players = event_local_schedule
    engine = LOOPREngine(now_ts=1_700_000_000)
    engine.rank_entities(matches, players)
    got = engine.analyze_match_impacts(7, [1, 2], event_id=10, perturbation_steps=steps)
    analyzer = engine.get_loo_analyzer()
    assert analyzer._win_solver._solve is None
    assert analyzer._loss_solver._solve is None
    expected = [analyzer.impact_of_match_on_entity_variant(
        7, p, variant=f"perturb_{steps}", event_id=10
    ) for p in (1, 2)]
    assert got == expected
    with pytest.raises(ValueError):
        engine.analyze_match_impacts(7, [1], event_id=10, perturbation_steps=0)


def test_match_cache_keeps_rated_players_and_per_side_references():
    frame = pl.DataFrame(
        {
            "match_id": [1, 1, 2, 3],
            "tournament_id": [10, 20, 10, 10],
            "winners": [[7, 8], [7], [99], [9, 7]],
            "losers": [[9, 99], [8], [7], []],
            "w_m": [2.0, 1.0, 1.0, 1.0],
            "share": [0.5, 0.25, 0.1, 0.1],
        }
    )
    # Player 99 has no rating. Match 2 has no rated winner and match 3 no loser.
    stub = SimpleNamespace(
        matches_df=frame, node_to_idx={7: 0, 8: 1, 9: 2}, _total_exposure=2.0
    )
    cache, index = LOOAnalyzer._build_match_cache(stub)

    assert list(cache) == [1, 2, 3]
    assert cache[2] == {10: None} and cache[3] == {10: None}
    team, single = cache[1][10], cache[1][20]
    for match, winners, losers in ((team, [0, 1], [2]), (single, [0], [1])):
        assert match.winner_indices.tolist() == winners
        assert match.loser_indices.tolist() == losers
        assert match.participant_indices.tolist() == winners + losers
        for indices in (
            match.winner_indices, match.loser_indices, match.participant_indices
        ):
            assert indices.dtype == np.int32
    assert (team.pair_weight, team.sigma) == (1.0, 0.25)
    assert (single.pair_weight, single.sigma) == (1.0, 0.125)
    assert team.estimated_bytes() == 40

    def ref(event_id: int, is_win: bool) -> EntityMatchRef:
        return EntityMatchRef(match_id=1, event_id=event_id, is_win=is_win)

    assert list(index) == [7, 8, 9]
    assert index == {
        7: (ref(10, True), ref(20, True)),
        8: (ref(10, True), ref(20, False)),
        9: (ref(10, False),),
    }

    stub.matches_df = pl.concat([frame, frame.head(1)])
    with pytest.raises(ValueError, match="Duplicate match_id 1 in event_id 10"):
        LOOAnalyzer._build_match_cache(stub)
