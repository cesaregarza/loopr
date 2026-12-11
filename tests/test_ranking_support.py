"""Regression tests for the offline ranking-support diagnostic."""

from pathlib import Path
import sys

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import ranking_support as support


def tiny_history():
    # Event-local match IDs repeat. Only player 1 plays in both tournaments.
    games = pl.DataFrame(
        {
            "event_id": [10, 20, 20, 30, 40],
            "match_id": [7, 7, 8, 7, 7],
            "completed_at": [1, 2, None, 3, 1],
            "winner_id": [1] * 5,
            "loser_id": [2] * 5,
            "walkover": [False, False, False, False, True],
        }
    )
    roster = pl.DataFrame(
        {
            "event_id": [10, 10, 10, 20, 20, 30, 30, 10],
            "group_id": [1, 1, 2, 1, 2, 1, 2, 2],
            "entity_id": [1, 9, 2, 1, 3, 4, 5, 99],
            "roster_created_at": [0, 0, 0, 0, 0, 0, 0, 3],
        }
    )
    apps = pl.DataFrame(
        {"event_id": [10, 30], "match_id": [7, 7], "group_id": [1, 1], "entity_id": [1, 4]}
    )
    return games, roster, apps


def test_cutoff_lineups_and_missing_comparisons():
    games, roster, apps = tiny_history()
    matches, people, actual, audit = support.snapshot(games, roster, apps, cutoff=3)
    assert (
        audit["fitted_matches"],
        audit["undated_matches"],
        audit["matches_at_or_after_cutoff"],
    ) == (2, 1, 1)
    assert actual["event_id"].to_list() == [10]
    counts = support.support_counts(matches, people, actual, 3)
    assert set(counts["entity_id"]) == {1, 2, 3}
    assert counts.filter(pl.col("entity_id") == 1).select(
        "events", "matches", "opponents", "teammates"
    ).row(0) == (2, 2, 2, 0)
    players, _, info = support.audit_ranking(
        games,
        roster,
        apps,
        cutoff=3,
        config=support.ranking_config("default"),
        repeats=4,
        top_k=(1, 3),
    )
    player = players.filter(pl.col("entity_id") == 1).row(0, named=True)
    assert player["both_fraction"] == 1
    assert player["comparable_fraction"] == player["stable_fraction"] == 0
    assert player["median_move_pp"] is None
    assert set(players.filter(pl.col("events") == 1)["both_fraction"]) == {0.0}
    assert info["top_k_overlap"][1]["valid_splits"] == 0
    assert info["event_band_meeting_rule"] is None


def test_duplicates_and_undated_inputs():
    games, roster, apps = tiny_history()
    with pytest.raises(ValueError, match="one decided match"):
        support.snapshot(pl.concat([games, games.head(1)]), roster, apps, 3)
    with pytest.raises(ValueError, match="dated snapshot"):
        support.snapshot(games.drop("completed_at"), roster, apps, 3)


def test_disjoint_balanced_splits_and_ties():
    events = list(range(9))
    rng = np.random.default_rng(9)
    for _ in range(10):
        left, right = support.split_events(events, rng)
        assert set(left).isdisjoint(right)
        assert set(left) | set(right) == set(events)
        assert abs(len(left) - len(right)) == 1
        assert all((i in left) != (i + 1 in left) for i in range(0, 8, 2))
    low, high = support.percentile_bounds([1, 1, 1])
    np.testing.assert_array_equal(high - low, [100, 100, 100])
    assert support.top_members({1: 2, 2: 1, 3: 1, 4: 0}, 2) == {1: 1.0, 2: 0.5, 3: 0.5}
    assert support.top_members({1: 2}, 2) == {}


def test_label_controls_zero_coverage_and_paired_baseline():
    players = pl.DataFrame(
        {
            "entity_id": [1, 2, 3, 4, 5],
            "score": [2.0, 1.0, 1.0, 0.0, -1.0],
            "events": [2, 2, 2, 1, 20],
            "matches": [4] * 5,
            "opponents": [3] * 5,
            "depth_pct": [0.0, 20.0, 45.0, 70.0, 100.0],
        }
    )
    labels = pl.DataFrame(
        {
            "entity_id": [1, 2, 3, 1, 4, 9],
            "stratum": ["a", "a", "a", "b", "c", "c"],
            "passed": [1, 0, 1, 0, 0, 1],
            "baseline_score": [1.0] * 6,
        }
    )
    result, counts = support.peer_agreement(players, labels, bootstrap=15)
    overall = result[0]
    assert counts["unmatched_label_rows"] == 1
    assert overall["label_players"] == 4
    assert overall["eligible_pairs"] == 2
    assert (overall["score"], overall["baseline_score"], overall["paired_delta"]) == (
        0.75,
        0.5,
        0.25,
    )
    assert overall["score_lo"] is None
    tail = next(r for r in result if r["axis"] == "depth_pct" and r["band"] == "75–100%")
    assert tail["population_players"] == 1 and tail["coverage_fraction"] == 0
    assert tail["eligible_pairs"] == 0 and tail["score"] is None
    with pytest.raises(ValueError, match="one binary"):
        support.peer_agreement(players, pl.concat([labels, labels.head(1)]))


def test_unranked_component_stays_in_denominator():
    matches = pl.DataFrame(
        {
            "event_id": [1, 2, 3],
            "match_id": [1, 1, 1],
            "completed_at": [1, 2, 3],
            "winner_id": [10, 10, 10],
            "loser_id": [20, 20, 20],
        }
    )
    people = pl.DataFrame(
        {
            "event_id": [1, 1, 1, 2, 2, 2, 3, 3],
            "group_id": [10, 10, 20, 10, 10, 20, 10, 20],
            "entity_id": [1, 2, 3, 1, 2, 3, 8, 9],
        }
    )
    args = dict(cutoff=4, config=support.ranking_config("default"), repeats=3, seed=33)
    players, bands, info = support.audit_ranking(matches, people, None, **args)
    repeated = support.audit_ranking(matches.reverse(), people.reverse(), None, **args)
    assert players.equals(repeated[0]) and bands.equals(repeated[1])
    assert info["appeared_players"] == 5 and info["full_ranked"] == 3
    assert players.filter(pl.col("entity_id").is_in([8, 9]))["score"].null_count() == 2
    assert bands.row(0, named=True)["players"] == 5
