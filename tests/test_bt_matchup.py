import math

import numpy as np
import pytest
from scipy.special import expit

from loopr import LOOPREngine, bt_matchup_margin
from loopr.example_data import build_quickstart_frames


def test_both_known_matches_original_one_parameter_bt():
    scores = {2: math.log(2), 4: math.log(4), 8: math.log(8)}
    # The harness counts each supplied roster slot once.
    a, b = (2, 4, 2), (8, 4)
    margin = bt_matchup_margin(scores, iter(a), iter(b))
    assert margin == pytest.approx(math.log(8 / 12))
    for slope in (0.1, 1.0, 7.0):
        expected = 8**slope / (8**slope + 12**slope)
        assert expit(slope * margin) == pytest.approx(expected)
        assert expit(-slope * margin) == pytest.approx(1 - expected)


def test_debutants_receive_one_unit_per_slot():
    scores = {17: math.log(3)}
    assert bt_matchup_margin(scores, [17, 91], [92, 93]) == pytest.approx(math.log(2))
    assert bt_matchup_margin(scores, [91, 92], [93, 94]) == 0
    assert bt_matchup_margin(scores, [91, 92], [93]) == pytest.approx(math.log(2))
    assert bt_matchup_margin(scores, [92, 93], [91, 17]) == pytest.approx(-math.log(2))


def test_strength_floor_and_extreme_log_scores():
    scores = {1: -1000.0, 2: -1100.0, 3: 1000.0, 4: 1001.0}
    assert bt_matchup_margin(
        {1: 1e300, 2: 1e300, 3: 1e300}, [1, 2], [3]
    ) == pytest.approx(math.log(2))
    assert bt_matchup_margin(scores, [1], [2]) == 0
    assert bt_matchup_margin(scores, [1], [3]) == pytest.approx(math.log(1e-12) - 1000)
    assert bt_matchup_margin(scores, [3, 4], [3]) == pytest.approx(math.log1p(math.e))
    assert bt_matchup_margin(
        {2**53 + 1: math.log(2)}, [2**53 + 1], [2**53 + 2]
    ) == pytest.approx(math.log(2))


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_invalid_input_is_distinct_from_a_known_roster_of_rookies(invalid):
    for a, b in (([], [1]), ([1], [])):
        with pytest.raises(ValueError, match="one player"):
            bt_matchup_margin({}, a, b)
    with pytest.raises(ValueError, match="finite"):
        bt_matchup_margin({1: invalid}, [1], [2])


@pytest.mark.parametrize("method", ["pagerank", "lineup"])
def test_public_scores_from_documented_inputs(method):
    data = build_quickstart_frames(seed=7)
    engine = LOOPREngine(now_ts=1703520800)
    fitted = engine.rank_entities(
        data["matches"],
        data["participants"],
        appearances=data["appearances"],
        method=method,
    )
    scores = dict(fitted.select("entity_id", "score").iter_rows())
    a, b = list(scores)[:7], list(scores)[7:10]
    native = math.log(
        sum(math.exp(scores[p]) for p in a) / sum(math.exp(scores[p]) for p in b)
    )
    assert np.isclose(bt_matchup_margin(scores, a, b), native, rtol=1e-12, atol=1e-12)
