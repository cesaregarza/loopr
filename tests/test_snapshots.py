"""Exercise snapshots and explanations through both public ranking paths."""

import polars as pl
import pytest

from loopr import LOOPREngine, assess_dataset_fit, rank_entities
from loopr.example_data import build_quickstart_frames

CUTOFF = 1_700_000_100


@pytest.mark.parametrize("method", ["pagerank", "lineup"])
def test_as_of_matches_manual_fit_and_excludes_future_side_tables(
    method, multi_event_neutral_tables
):
    data = multi_event_neutral_tables
    matches = data["matches"].with_columns(
        pl.col("completed_at").alias("created_at"),
        pl.lit(None, dtype=pl.Int64).alias("completed_at"),
    )
    people = data["participants"].with_columns(
        pl.lit(CUTOFF - 60).alias("roster_created_at")
    )
    # A late addition to an existing team, a future team in the same event
    # and a match ID reused at a later event must not affect the snapshot.
    people = people.vstack(
        people.head(1).with_columns(
            pl.lit(99, dtype=pl.Int64).alias("entity_id"),
            pl.lit(CUTOFF).alias("roster_created_at"),
        )
    )
    matches = matches.with_columns(pl.Series("match_id", [10, 11, 10]))
    appearances = pl.DataFrame(
        {"event_id": [2, 1], "match_id": [10, 11], "entity_id": [999, 1000]}
    )
    engine = LOOPREngine(as_of=CUTOFF)
    board = engine.rank_entities(
        matches, people, appearances=appearances, method=method
    )
    manual = rank_entities(
        data["matches"].head(1),
        data["participants"].head(8),
        now_ts=CUTOFF,
        method=method,
    )
    assert sorted(board["entity_id"]) == list(range(1, 9))
    assert board.sort("entity_id")["score"].to_list() == pytest.approx(
        manual.sort("entity_id")["score"].to_list()
    )
    assert engine.explain_player(1)["matches"] == 1
    assert list(engine.tournament_influence) == [1]
    assert (
        assess_dataset_fit(matches, people, appearances, as_of=CUTOFF).metrics[
            "total_matches"
        ]
        == 1
    )
    assert rank_entities(matches, people, as_of=CUTOFF, method=method).height == 8


def test_snapshot_errors_and_clock(multi_event_neutral_tables):
    m, p = (multi_event_neutral_tables[k] for k in ("matches", "participants"))
    with pytest.raises(ValueError, match="as_of"):
        rank_entities(m, p, now_ts=123, as_of=456)
    with pytest.raises(ValueError, match="completed_at"):
        rank_entities(m.drop("completed_at"), p, as_of=CUTOFF)
    with pytest.raises(ValueError, match="finite"):
        rank_entities(
            m.with_columns(pl.lit(float("nan")).alias("completed_at")), p, as_of=CUTOFF
        )
    with pytest.raises(ValueError, match="before"):
        rank_entities(m, p, as_of=0)
    assert LOOPREngine(as_of=0).clock.now == 0
    with pytest.raises(ValueError, match="tie_method"):
        rank_entities(m, p, tie_method="random")


@pytest.mark.parametrize("method", ["pagerank", "lineup"])
def test_explanation_and_comparison(method):
    data = build_quickstart_frames()
    engine = LOOPREngine(now_ts=1703520800)
    with pytest.raises(ValueError, match="rank_entities"):
        engine.explain_player(1)
    board = engine.rank_entities(
        data["matches"],
        data["participants"],
        appearances=data["appearances"],
        method=method,
    )
    ada = engine.explain_player(1)
    assert (ada["wins"], ada["losses"], ada["matches"], ada["events"]) == (4, 6, 10, 4)
    assert ada["score"] == board.filter(pl.col("entity_id") == 1)["score"].item()
    assert engine._loo_analyzer is None
    pair = engine.compare_players(1, 6)
    assert pair["support"].distinguishing_games == 17
    assert pair["score_gap"] == ada["score"] - engine.explain_player(6)["score"]
    with pytest.raises(ValueError, match="absent"):
        engine.explain_player(999)
    with pytest.raises(ValueError, match="distinct"):
        engine.compare_players(1, 1)
    with pytest.raises(ValueError, match="nonnegative"):
        engine.explain_player(1, impacts=-1)
    if method == "pagerank":
        assert engine.explain_player(1, impacts=2)["impacts"].height == 2
    else:
        with pytest.raises(ValueError, match="PageRank"):
            engine.explain_player(1, impacts=2)
    with pytest.raises(ValueError):
        engine.rank_entities(data["matches"], data["participants"], method="invalid")
    with pytest.raises(ValueError, match="rank_entities"):
        engine.explain_player(1)


def test_no_gap_for_inseparable_or_disconnected_players(multi_event_neutral_tables):
    engine = LOOPREngine(now_ts=CUTOFF)
    engine.rank_entities(**multi_event_neutral_tables, component_policy="allow")
    assert engine.compare_players(1, 2)["score_gap"] is None
    assert engine.compare_players(1, 13)["score_gap"] is None


def test_snapshot_rejects_ambiguous_appearance_keys(multi_event_neutral_tables):
    data = multi_event_neutral_tables
    games = data["matches"].with_columns(pl.Series("match_id", [10, 10, 11]))
    apps = pl.DataFrame({"event_id": [1], "match_id": [10], "entity_id": [1]})
    with pytest.raises(ValueError, match="unique"):
        rank_entities(games, data["participants"], appearances=apps, as_of=CUTOFF)
