import numpy as np
import polars as pl
import pytest

from loopr import ExposureLogOddsConfig, LOOPREngine, rank_entities
from loopr.algorithms._teammates import teammate_log_scores
from loopr.example_data import build_quickstart_frames


def test_teammate_adjustment_matches_independent_dense_equation():
    ids = [2, 7, 19, 31, 42, 80, 99]
    scores = np.array([1.0, 0.6, 0.55, -0.1, -0.1, 0.4, 1.5])
    rows = [
        ([2, 7], [19], 2.0),
        ([2], [7, 19], 1.0),
        ([31, 42], [80], 0.4),
        ([99], [2, 7, 19], 0.0),
    ]
    matches = pl.DataFrame(rows, orient="row", schema=["winners", "losers", "weight"])
    gram = np.zeros((len(ids), len(ids)))
    for left, right, weight in rows:
        for side in (left, right):
            indices = [ids.index(i) for i in side]
            gram[np.ix_(indices, indices)] += weight / len(side)
    exposure = gram.sum(axis=1)
    active = exposure > 0
    expected = scores.copy()
    expected[active] = np.linalg.solve(
        np.diag(exposure[active]) + gram[np.ix_(active, active)],
        2 * exposure[active] * scores[active],
    )
    actual = teammate_log_scores(matches, ids, scores)
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    np.testing.assert_allclose(exposure @ actual, exposure @ scores, atol=1e-12)
    assert actual[3] == actual[4]
    assert actual[-1] == scores[-1]


def test_small_lineup_example():
    matches = pl.DataFrame({
        "winners": [[2, 7], [2, 7], [2], [7]],
        "losers": [[19]] * 4,
        "weight": [1.0] * 4,
    })
    actual = teammate_log_scores(matches, [2, 7, 19], np.array([1.0, 0.6, 0.55]))
    np.testing.assert_allclose(actual, [1.1, 0.5, 0.55], atol=1e-12)


def test_public_output_with_appearances_permutation_and_log_units():
    frames = build_quickstart_frames(seed=17)
    inputs = {name: frames[name] for name in ("matches", "participants", "appearances")}
    now = inputs["matches"]["completed_at"].max() + 90 * 86400
    original = rank_entities(**inputs, now_ts=now).sort("entity_id")
    adjusted = rank_entities(**inputs, now_ts=now, include_teammate_score=True).sort("entity_id")
    assert adjusted.drop("teammate_log_score").columns == original.columns
    for col in original.columns:
        np.testing.assert_allclose(adjusted[col], original[col], atol=1e-12)
    assert not np.allclose(adjusted["score"], adjusted["teammate_log_score"])
    reverse = {k: v.reverse() for k, v in inputs.items()}
    ratios = rank_entities(
        **reverse, now_ts=now, include_teammate_score=True,
        config=ExposureLogOddsConfig(apply_log_transform=False),
    ).sort("entity_id")
    np.testing.assert_allclose(ratios["teammate_log_score"], adjusted["teammate_log_score"], atol=1e-12)


def test_singletons_disconnected_and_empty_refit():
    matches = pl.DataFrame({
        "event_id": [1, 2], "match_id": [7, 7], "winner_id": [10, 30], "loser_id": [20, 40],
    })
    players = pl.DataFrame({
        "event_id": [1, 1, 2, 2], "group_id": [10, 20, 30, 40], "entity_id": [2, 7, 19, 31],
    })
    engine = LOOPREngine(now_ts=1_700_000_000, config=ExposureLogOddsConfig(use_tick_tock_active=False))
    for policy, expected_rows in (("allow", 4), ("keep_largest", 2)):
        result = engine.rank_entities(matches, players, component_policy=policy, include_teammate_score=True)
        assert result.height == expected_rows
        np.testing.assert_array_equal(result["score"], result["teammate_log_score"])
    with pytest.raises(ValueError, match="disconnected"):
        engine.rank_entities(matches, players, component_policy="error", include_teammate_score=True)
    byes = matches.with_columns(pl.lit(True).alias("walkover"))
    empty = engine.rank_entities(byes, players, include_teammate_score=True)
    assert empty.is_empty()
    assert empty.schema["teammate_log_score"] == pl.Float64
