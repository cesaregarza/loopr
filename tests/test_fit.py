import polars as pl
import pytest

from loopr import assess_dataset_fit
from loopr.fit import DatasetFitCheck, DatasetFitReport


def test_complete_appearances_do_not_guarantee_separable_teammates(
    single_match_neutral_tables,
):
    report = assess_dataset_fit(
        single_match_neutral_tables["matches"],
        single_match_neutral_tables["participants"],
        single_match_neutral_tables["appearances"],
    )

    assert report.overall_status == "usable_with_caution"
    assert report.metrics["appearance_match_coverage"] == 1.0
    assert report.metrics["entity_graph_largest_component_fraction"] == 1.0
    # Only four of the eight registered players took part.
    assert report.metrics["player_count"] == 4
    assert report.metrics["resolved_match_count"] == 1
    assert report.metrics["unique_lineup_count"] == 2
    assert report.metrics["median_teammates"] == 1
    assert report.metrics["inseparable_player_count"] == 4
    assert report.metrics["excluded_player_count"] == 0
    assert report.inseparable_groups == ((1, 2), (5, 6))
    warnings = [item for item in report.checks if item.status != "pass"]
    assert [(item.name, item.status, item.value) for item in warnings] == [
        ("individual_separation", "warn", 4)
    ]


def test_assess_dataset_fit_warns_on_large_rosters_without_appearances(
    single_match_neutral_tables,
):
    report = assess_dataset_fit(
        single_match_neutral_tables["matches"],
        single_match_neutral_tables["participants"],
    )

    assert report.overall_status == "usable_with_caution"
    assert any(
        check.name == "roster_fallback_risk" and check.status == "warn"
        for check in report.checks
    )


def test_assess_dataset_fit_flags_multi_team_membership_without_appearances():
    matches = pl.DataFrame(
        {
            "event_id": [1],
            "match_id": [10],
            "winner_id": [100],
            "loser_id": [200],
        }
    )
    participants = pl.DataFrame(
        {
            "event_id": [1, 1, 1],
            "group_id": [100, 200, 100],
            "entity_id": [1, 1, 2],
        }
    )

    report = assess_dataset_fit(matches, participants)

    assert report.overall_status == "poor_fit"
    assert any(
        check.name == "multi_team_membership_without_appearances"
        and check.status == "fail"
        for check in report.checks
    )


def test_assess_dataset_fit_flags_missing_team_rosters(
    single_match_neutral_tables,
):
    participants = single_match_neutral_tables["participants"].filter(
        pl.col("group_id") != 11
    )
    report = assess_dataset_fit(
        single_match_neutral_tables["matches"],
        participants,
        single_match_neutral_tables["appearances"],
    )

    assert report.overall_status == "poor_fit"
    assert any(
        check.name == "team_rosters" and check.status == "fail"
        for check in report.checks
    )
    assert any(
        check.name == "entity_graph_connectivity" and check.status == "fail"
        for check in report.checks
    )


def test_assess_dataset_fit_allows_tiny_tail_of_unresolved_matches():
    matches = pl.DataFrame(
        {
            "event_id": [1] * 101,
            "match_id": list(range(101)),
            "winner_id": [100] * 101,
            "loser_id": ([200] * 100) + [300],
        }
    )
    participants = pl.DataFrame(
        {
            "event_id": [1, 1],
            "group_id": [100, 200],
            "entity_id": [1, 2],
        }
    )

    report = assess_dataset_fit(matches, participants)

    assert report.overall_status == "poor_fit"
    assert report.metrics["resolvable_match_count"] == 100
    assert report.metrics["entity_graph_component_count"] == 1
    assert any(
        check.name == "team_rosters" and check.status == "fail"
        for check in report.checks
    )
    assert any(
        check.name == "entity_graph_connectivity" and check.status == "pass"
        for check in report.checks
    )


def test_assess_dataset_fit_warns_on_partial_resolvable_coverage():
    matches = pl.DataFrame(
        {
            "event_id": [1] * 10,
            "match_id": list(range(10)),
            "winner_id": ([100] * 4) + ([100] * 6),
            "loser_id": ([200] * 4) + ([300] * 6),
        }
    )
    participants = pl.DataFrame(
        {
            "event_id": [1, 1],
            "group_id": [100, 200],
            "entity_id": [1, 2],
        }
    )

    report = assess_dataset_fit(matches, participants)

    assert report.overall_status == "poor_fit"
    assert report.metrics["resolvable_match_count"] == 4
    assert report.metrics["entity_graph_component_count"] == 1
    assert any(
        check.name == "team_rosters" and check.status == "fail"
        for check in report.checks
    )
    assert any(
        check.name == "entity_graph_connectivity" and check.status == "pass"
        for check in report.checks
    )


def test_assess_dataset_fit_warns_on_sparse_appearance_coverage():
    matches = pl.DataFrame(
        {
            "event_id": [1],
            "match_id": [10],
            "winner_id": [100],
            "loser_id": [200],
        }
    )
    participants = pl.DataFrame(
        {
            "event_id": [1, 1],
            "group_id": [100, 200],
            "entity_id": [1, 2],
        }
    )
    appearances = pl.DataFrame(
        {
            "event_id": [1],
            "match_id": [10],
            "entity_id": [1],
            "group_id": [100],
        }
    )

    report = assess_dataset_fit(matches, participants, appearances)

    assert report.overall_status == "usable_with_caution"
    assert report.metrics["appearance_match_coverage"] == 0.5
    assert any(
        check.name == "appearance_match_coverage" and check.status == "warn"
        for check in report.checks
    )


def test_assess_dataset_fit_flags_fragmented_entity_graph():
    matches = pl.DataFrame(
        {
            "event_id": [1, 2],
            "match_id": [10, 20],
            "winner_id": [100, 300],
            "loser_id": [200, 400],
        }
    )
    participants = pl.DataFrame(
        {
            "event_id": [1, 1, 2, 2],
            "group_id": [100, 200, 300, 400],
            "entity_id": [1, 2, 3, 4],
        }
    )

    report = assess_dataset_fit(matches, participants)

    assert report.overall_status == "poor_fit"
    assert report.metrics["entity_graph_component_count"] == 2
    assert any(
        check.name == "entity_graph_connectivity" and check.status == "fail"
        for check in report.checks
    )


def test_assess_dataset_fit_warns_when_disconnect_is_tiny_share_tail():
    matches = pl.DataFrame(
        {
            "event_id": ([1] * 1000) + [2],
            "match_id": list(range(1001)),
            "winner_id": ([100] * 1000) + [300],
            "loser_id": ([200] * 1000) + [400],
        }
    )
    participants = pl.DataFrame(
        {
            "event_id": ([1] * 2) + ([2] * 2),
            "group_id": [100, 200, 300, 400],
            "entity_id": [1, 2, 3, 4],
        }
    )

    report = assess_dataset_fit(matches, participants)

    assert report.overall_status == "usable_with_caution"
    assert report.metrics["entity_graph_component_count"] == 2
    assert report.metrics["player_count"] == 4
    assert report.metrics["excluded_player_count"] == 2
    assert report.metrics["median_teammates"] == 0
    assert report.metrics["unique_lineup_count"] == 4
    assert report.inseparable_groups == ()
    assert report.metrics["entity_graph_disconnected_share_fraction"] == pytest.approx(
        1 / 1001
    )
    assert any(
        check.name == "entity_graph_connectivity" and check.status == "warn"
        for check in report.checks
    )


def test_dataset_fit_report_to_dataframe_handles_mixed_value_types():
    report = DatasetFitReport(
        overall_status="usable_with_caution",
        checks=(
            DatasetFitCheck("one", "pass", "integer", 1),
            DatasetFitCheck("two", "warn", "float", 0.5),
            DatasetFitCheck("three", "pass", "none", None),
        ),
        metrics={},
    )

    frame = report.to_dataframe()

    assert frame.schema["value"] == pl.Float64
    assert frame["value"].to_list() == [1.0, 0.5, None]


def test_separation_survives_renamed_teams_repeated_ids_and_reordered_rows():
    # 1 and 2 stay together across all three events. 3 and 4 switch sides,
    # 6 sits out once, and the final match repeats the first lineups in reverse.
    matches = pl.DataFrame(
        {
            "event_id": [1, 2, 3],
            "match_id": [7, 7, 7],
            "winner_id": [10, 20, 30],
            "loser_id": [11, 21, 31],
            "completed_at": [100, 200, 300],
        }
    )
    participants = pl.DataFrame(
        [
            (event, event * 10 + side, player)
            for event, lineups in enumerate(
                [
                    ([1, 2, 3], [4, 5, 6]),
                    ([2, 1, 4], [3, 5, 7]),
                    ([6, 5, 4], [3, 2, 1]),
                ],
                start=1,
            )
            for side, lineup in enumerate(lineups)
            for player in lineup
        ],
        schema=["event_id", "group_id", "entity_id"],
        orient="row",
    )
    appearances = participants.with_columns(pl.lit(7, dtype=pl.Int64).alias("match_id"))
    early = assess_dataset_fit(matches, participants, appearances, as_of=200)
    assert early.inseparable_groups == ((1, 2, 3), (4, 5, 6))
    assert early.metrics["player_count"] == 6
    for reverse in (False, True):
        report = assess_dataset_fit(
            matches.reverse() if reverse else matches,
            participants,
            appearances.reverse(),
        )
        assert report.inseparable_groups == ((1, 2),)
        assert report.metrics["inseparable_player_count"] == 2
        assert report.metrics["resolved_match_count"] == 3
        assert report.metrics["unique_lineup_count"] == 4
        assert report.metrics["median_teammates"] == 3


def test_separation_uses_per_side_fallback_and_player_weighted_median(
    single_match_neutral_tables,
):
    tables = single_match_neutral_tables
    partial = tables["appearances"].filter(pl.col("group_id") == 10)
    report = assess_dataset_fit(tables["matches"], tables["participants"], partial)
    assert report.inseparable_groups == ((1, 2), (5, 6, 7, 8))
    # Two players had one teammate and four had three.
    assert report.metrics["median_teammates"] == 3
    assert report.metrics["player_count"] == 6


def test_no_individual_evidence_from_walkovers(single_match_neutral_tables):
    tables = single_match_neutral_tables
    matches = tables["matches"].with_columns(pl.lit(True).alias("walkover"))
    report = assess_dataset_fit(matches, tables["participants"])
    assert report.overall_status == "poor_fit"
    assert report.metrics["player_count"] == report.metrics["resolved_match_count"] == 0
    assert report.metrics["median_teammates"] is None
    assert report.inseparable_groups == ()
    assert not any(item.name == "individual_separation" for item in report.checks)


def test_quickstart_separates_every_player():
    from loopr.example_data import build_quickstart_frames

    data = build_quickstart_frames()
    report = assess_dataset_fit(
        data["matches"], data["participants"], data["appearances"]
    )
    assert report.overall_status == "good_fit"
    assert report.inseparable_groups == ()
    assert report.metrics["player_count"] == 20
    assert report.metrics["resolved_match_count"] == 28
    assert report.metrics["unique_lineup_count"] == 45
    assert report.metrics["median_teammates"] == 12
    assert report.metrics["inseparable_player_count"] == 0
