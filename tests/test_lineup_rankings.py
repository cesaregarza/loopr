import numpy as np
import polars as pl
import pytest

from loopr import ExposureLogOddsConfig, LOOPREngine, rank_entities
from loopr.algorithms._lineup import (
    _with_recurring_lineups,
    lineup_design,
    rank_resolved_lineups,
)
from loopr.core.connectivity import (
    analyze_graph_connectivity,
    analyze_match_connectivity,
)
from loopr.core.preparation import prepare_graph_inputs
from loopr.example_data import build_quickstart_frames


def test_lineup_against_dense_oracle_with_repeats_and_unequal_sides():
    ids = [2, 7, 11, 19, 31, 41, 99]
    first = [2, 7]
    other = [11, 19, 31]
    rows = [
        (first, other, 2.0),
        (other, first, 0.25),
        (first, [11], 0.5),
        ([41], [7, 19], 0.8),
        ([7, 19], [41], 0.0),
    ]
    # Positive-weight games contain two recurring exact rosters, first and other.
    # Build the oracle directly from the equations, independently of sparse assembly.
    X = np.zeros((len(rows), len(ids) + 2))
    for row, (a, b, _) in enumerate(rows):
        h = (2 / (1 / len(a) + 1 / len(b))) ** 0.5
        for sign, side in ((1, a), (-1, b)):
            for player in side:
                X[row, ids.index(player)] += sign * h / len(side)
            if side in (first, other):
                X[row, len(ids) + (side == other)] += sign
    w = np.array([row[2] for row in rows])
    expected = np.linalg.solve(
        np.eye(X.shape[1]) + X.T @ (w[:, None] * X) / 4, X.T @ w / 2
    )
    matches = pl.DataFrame(
        rows, orient="row", schema=["winners", "losers", "weight"]
    ).with_columns(pl.lit(100.0).alias("ts"))
    cfg = ExposureLogOddsConfig(use_tick_tock_active=False)
    _, fitted = rank_resolved_lineups(matches, ids, cfg, 100.0)
    np.testing.assert_allclose(fitted.scores, expected[: len(ids)], atol=1e-10)
    assert fitted.scores[-1] == 0
    _, reverse = rank_resolved_lineups(
        matches.reverse().select(
            pl.col("losers").list.reverse().alias("winners"),
            pl.col("winners").list.reverse().alias("losers"),
            "ts",
            "weight",
        ),
        ids,
        cfg,
        100.0,
    )
    np.testing.assert_allclose(reverse.scores, -fitted.scores, atol=1e-10)


def test_recurring_roster_columns_use_sorted_rosters_and_positive_games():
    rows = [
        ([2, 10], [1, 2, 3], 1.0),
        ([10, 2], [3, 2], 1.0),  # The same roster in another player order.
        ([2, 3], [2, 1], 0.5),
        ([1, 2], [3, 1, 2], 2.0),
        ([4, 6], [5], 1.0),
        ([6, 4], [2, 10], 0.0),  # A game of zero weight is not counted.
        ([7, 8], [8, 7], 1.0),  # A roster facing itself is counted once.
        ([5], [9], 1.0),
        ([5], [9], 1.0),  # Single players never get a roster column.
        ([7, 8], [9], 0.0),
    ]
    matches = pl.DataFrame(rows, orient="row", schema=["winners", "losers", "weight"])
    design = lineup_design(matches, list(range(1, 11)))
    result = _with_recurring_lineups(design, matches)

    # Columns are ordered as the rosters sort: (1, 2), (1, 2, 3), (2, 3), (2, 10).
    expected = np.zeros((len(rows), 4))
    expected[0, [3, 1]] = 1, -1
    expected[1, [3, 2]] = 1, -1
    expected[2, [2, 0]] = 1, -1
    expected[3, [0, 1]] = 1, -1
    expected[5, 3] = -1  # A recurring roster keeps its games of zero weight.
    assert result.format == "csr" and result.shape == (len(rows), 14)
    assert np.array_equal(result[:, :10].toarray(), design.toarray())
    assert np.array_equal(result[:, 10:].toarray(), expected)
    # Without a recurring roster the design is returned as it is.
    rest = design[4:]
    assert _with_recurring_lineups(rest, matches[4:]) is rest


def test_singleton_laplacian_ties_and_state_reset():
    matches = pl.DataFrame(
        {
            "event_id": [1],
            "match_id": [1],
            "winner_id": [10],
            "loser_id": [20],
            "completed_at": [100.0],
        }
    )
    players = pl.DataFrame(
        {"event_id": [1, 1], "group_id": [10, 20], "entity_id": [7, 2]}
    )
    engine = LOOPREngine(
        ExposureLogOddsConfig(use_tick_tock_active=False), now_ts=100.0
    )
    engine.rank_entities(matches, players)
    engine.prepare_loo_analyzer()
    result = engine.rank_entities(matches, players, method="lineup")
    assert result.columns == ["player_rank", "entity_id", "score", "exposure"]
    np.testing.assert_allclose(result["score"], [1 / 3, -1 / 3], atol=1e-12)
    assert engine.get_loo_analyzer() is None
    with pytest.raises(ValueError, match="PageRank fit"):
        engine.analyze_match_impact(1, 7)
    tied_players = pl.concat(
        [players, players.with_columns((pl.col("entity_id") + 100).alias("entity_id"))]
    )
    tied = engine.rank_entities(matches, tied_players, method="lineup")
    np.testing.assert_allclose(
        tied["score"], np.repeat(tied["score"].to_numpy()[::2], 2), atol=1e-12
    )
    assert tied["entity_id"].to_list() == [7, 107, 2, 102]
    empty = engine.rank_entities(
        matches.with_columns(pl.lit(True).alias("walkover")), players, method="lineup"
    )
    assert empty.schema == result.schema and empty.is_empty()
    engine.rank_entities(matches, players)
    assert engine.analyze_match_impact(1, 7)["ok"]


def test_lineup_public_policy_inactivity_and_exposure():
    data = build_quickstart_frames(seed=7)
    args = {k: data[k] for k in ("matches", "participants", "appearances")}
    now = args["matches"]["completed_at"].max() + 60 * 86400
    before = rank_entities(**args, now_ts=now, method="lineup").sort("entity_id")
    cfg = ExposureLogOddsConfig(apply_log_transform=False)
    cfg.engine.min_exposure = float(before["exposure"].median())
    after = rank_entities(**args, now_ts=now, config=cfg, method="lineup").sort(
        "entity_id"
    )
    kept = before.filter(pl.col("exposure") >= cfg.engine.min_exposure)
    assert after["entity_id"].to_list() == kept["entity_id"].to_list()
    np.testing.assert_allclose(after["score"], np.exp(kept["score"]), atol=1e-11)
    graph = rank_entities(**args, now_ts=now).sort("entity_id")
    np.testing.assert_allclose(graph["exposure"], before["exposure"], atol=1e-12)
    with pytest.raises(ValueError, match="include_teammate_score"):
        rank_entities(**args, now_ts=now, method="lineup", include_teammate_score=True)
    with pytest.raises(ValueError, match="method must"):
        rank_entities(**args, now_ts=now, method="unknown")


@pytest.mark.parametrize("reverse", [False, True])
def test_match_stars_have_same_component_report_as_all_opponent_pairs(reverse):
    big = 2**53
    m = pl.DataFrame(
        {
            "winners": [[big + 1, big + 2], [big + 4], [big + 9], [big + 12]],
            "losers": [[big + 3, big + 4], [big + 5], [big + 10, big + 11], [big + 12]],
            "share": [1.0, 0.0, 2.0, 0.0],
            "weight": [4.0, 0.0, 4.0, 0.0],
        }
    )
    if reverse:
        m = m.reverse()
    assert analyze_match_connectivity(m) == analyze_graph_connectivity(
        prepare_graph_inputs(m)
    )
    assert analyze_match_connectivity(m.clear()) == analyze_graph_connectivity(
        prepare_graph_inputs(m.clear())
    )


@pytest.mark.parametrize(
    "policy,expected", [("allow", 4), ("keep_largest", 2), ("error", 0)]
)
def test_lineup_disconnected_policies(policy, expected):
    matches = pl.DataFrame(
        {
            "event_id": [1, 2],
            "match_id": [7, 7],
            "winner_id": [1, 3],
            "loser_id": [2, 4],
        }
    )
    players = pl.DataFrame(
        {"event_id": [1, 1, 2, 2], "group_id": [1, 2, 3, 4], "entity_id": [1, 2, 3, 4]}
    )
    cfg = ExposureLogOddsConfig(use_tick_tock_active=False)
    args = dict(now_ts=100.0, method="lineup", component_policy=policy, config=cfg)
    if policy == "error":
        with pytest.raises(ValueError, match="disconnected"):
            rank_entities(matches, players, **args)
    else:
        with pytest.warns(UserWarning, match="disconnected"):
            ranked = rank_entities(matches, players, **args)
        assert ranked.height == expected
