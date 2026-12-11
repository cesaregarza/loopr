from collections import Counter

import numpy as np
import polars as pl
import pytest

from loopr import ExposureLogOddsConfig, LOOPREngine
from loopr.core.config import DecayConfig


def rank(engine, rows, method="lineup", policy="allow"):
    matches, people = [], []
    weights = {}
    for event, (left, right, weight) in enumerate(rows, 1):
        matches.append((event, 7, 10, 20, 100))
        people.extend(
            (event, group, p) for group, side in ((10, left), (20, right)) for p in side
        )
        weights[event] = weight
    matches = pl.DataFrame(
        matches,
        orient="row",
        schema=["event_id", "match_id", "winner_id", "loser_id", "completed_at"],
    )
    people = pl.DataFrame(
        people, orient="row", schema=["event_id", "group_id", "entity_id"]
    )
    engine.rank_entities(
        matches,
        people,
        tournament_influence=weights,
        component_policy=policy,
        method=method,
    )
    return matches, people


def make_engine():
    config = ExposureLogOddsConfig(use_tick_tock_active=False, decay=DecayConfig(0))
    return LOOPREngine(config, now_ts=101)


@pytest.mark.parametrize("method", ["pagerank", "lineup"])
def test_comparison_matches_dense_oracle_and_inseparable_pair(method):
    rows = [
        ((1, 2), (3, 4, 5), 2.0),
        ((3, 4, 5), (1, 2), 0.5),
        ((1, 2), (3,), 1.0),
        ((4,), (5,), 0.25),
        ((3,), (4,), 0.0),
    ]
    engine = make_engine()
    rank(engine, rows, method)
    counts = Counter(
        side for a, b, w in rows if w > 0 for side in (a, b) if len(side) > 1
    )
    rosters = [s for s, count in counts.items() if count >= 2]
    design = np.zeros((len(rows), 5 + len(rosters)))
    for i, (a, b, w) in enumerate(rows):
        scale = (2.0 / (1.0 / len(a) + 1.0 / len(b))) ** 0.5
        for sign, side in ((1.0, a), (-1.0, b)):
            for player in side:
                design[i, player - 1] += sign * scale / len(side)
            if side in rosters:
                design[i, 5 + rosters.index(side)] += sign
        design[i] *= 0.5 * np.sqrt(w)
    c = np.zeros(design.shape[1])
    c[0], c[3] = 1.0, -1.0
    expected = c @ np.linalg.solve(np.eye(len(c)) + design.T @ design, c) / 2
    observed = engine.lineup_pair_support(1, 4)
    assert observed.same_component
    assert (observed.games_a, observed.games_b, observed.distinguishing_games) == (
        3,
        3,
        4,
    )
    assert observed.remaining_variance_fraction == pytest.approx(expected)
    assert engine.lineup_pair_support(
        4, 1
    ).remaining_variance_fraction == pytest.approx(expected)
    twins = engine.lineup_pair_support(1, 2)
    assert twins.games_a == twins.games_b == 3
    assert twins.distinguishing_games == 0
    assert twins.remaining_variance_fraction == 1.0
    with pytest.raises(ValueError, match="absent"):
        engine.lineup_pair_support(1, 999)
    with pytest.raises(ValueError, match="distinct"):
        engine.lineup_pair_support(1, 1)


def test_positive_weight_connections_and_refit_invalidation():
    engine = make_engine()
    with pytest.raises(ValueError, match="nonempty"):
        engine.lineup_pair_support(1, 2)
    rows = [((1,), (2,), 1.0), ((3,), (4,), 1.0), ((2,), (3,), 0.0)]
    rank(engine, rows, "pagerank")
    disconnected = engine.lineup_pair_support(1, 4)
    assert not disconnected.same_component
    assert disconnected.remaining_variance_fraction is None
    assert (disconnected.games_a, disconnected.games_b) == (1, 1)
    rows[-1] = ((2,), (3,), 2.0)
    m, p = rank(engine, rows)
    assert engine.lineup_pair_support(1, 4).remaining_variance_fraction < 1
    engine.rank_entities(m.with_columns(pl.lit(True).alias("walkover")), p)
    with pytest.raises(ValueError, match="nonempty"):
        engine.lineup_pair_support(1, 4)


def test_largest_component_limits_available_entities():
    engine = make_engine()
    rank(
        engine,
        [((1,), (2,), 4.0), ((2,), (5,), 3.0), ((3,), (4,), 1.0)],
        policy="keep_largest",
    )
    assert engine.lineup_pair_support(1, 5).same_component
    with pytest.raises(ValueError, match="absent"):
        engine.lineup_pair_support(1, 3)
