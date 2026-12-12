"""Aggregate separation by participation using invented, event-local lineups."""

import polars as pl

from loopr import assess_dataset_fit
from loopr.cli import main
from loopr.players import _player_tables


def test_activity_counts_players_once_across_resolved_events():
    # The second event reuses a match ID. Players 1 and 2 stay together, as do
    # 4 and 5. Each pair also has a third teammate who plays just one game apart.
    matches = pl.DataFrame(
        {
            "event_id": [1, 2],
            "match_id": [7, 7],
            "winner_id": [10, 10],
            "loser_id": [11, 11],
            "completed_at": [100, 200],
        }
    )
    participants = pl.DataFrame(
        {
            "event_id": [1] * 7 + [2] * 3,
            "group_id": [10] * 4 + [11] * 3 + [10, 10, 11],
            "entity_id": [1, 2, 3, 7, 4, 5, 6, 1, 2, 6],
        }
    )
    # Player 7 never took the field. Fall back to rosters for the other sides.
    appearances = pl.DataFrame(
        {
            "event_id": [1] * 3,
            "match_id": [7] * 3,
            "group_id": [10] * 3,
            "entity_id": [1, 2, 3],
        }
    )
    data = (matches, participants, appearances)
    baseline = assess_dataset_fit(*data)
    assert baseline.activity is None
    report = assess_dataset_fit(*data, by_activity=True)
    assert report.overall_status == baseline.overall_status
    assert report.metrics == baseline.metrics
    assert report.inseparable_groups == ((1, 2), (4, 5))
    assert report.activity.columns == [
        "events",
        "players",
        "inseparable",
        "one_or_two_apart",
    ]
    assert report.activity.rows() == [("1", 3, 2, 1), ("2+", 3, 2, 1), ("All", 6, 4, 2)]
    earlier = assess_dataset_fit(*data, by_activity=True, as_of=200)
    assert earlier.activity.rows() == [
        ("1", 6, 6, 0),
        ("2+", 0, 0, 0),
        ("All", 6, 6, 0),
    ]


def test_opponents_count_once_and_three_games_apart_leave_the_band():
    # In game two, both pairs face their old teammates. Games three and
    # four repeat a head-to-head without the other former teammates.
    games = [([1, 2], [3, 4]), ([1, 3], [2, 4]), ([1], [2]), ([2], [1])]
    for length, expected in [(2, 4), (3, 4), (4, 2)]:
        data = _player_tables(games[:length])
        report = assess_dataset_fit(
            data.matches, data.participants, data.appearances, by_activity=True
        )
        assert report.activity.rows()[-1] == ("All", 4, 0, expected)


def test_solo_players_and_empty_schedules(single_match_neutral_tables):
    data = _player_tables([([1], [2])])
    report = assess_dataset_fit(data.matches, data.participants, by_activity=True)
    assert report.activity.rows()[-1] == ("All", 2, 0, 0)
    frames = single_match_neutral_tables
    empty = assess_dataset_fit(
        frames["matches"].clear(), frames["participants"], by_activity=True
    )
    assert empty.activity is None and empty.overall_status == "poor_fit"


def test_activity_cli_is_optional_and_aggregated(tmp_path, capsys):
    path = tmp_path / "games.csv"
    path.write_text(
        "date,winners,losers\n2025-06-01,Ada|Bo,Cora|Dan\n2025-06-02,Ada|Dan,Bo|Cora\n"
    )
    assert main(["check", str(path)]) == 0
    assert "Fewest matches" not in capsys.readouterr().out
    assert main(["check", str(path), "--by-activity"]) == 0
    output = capsys.readouterr().out
    assert "Single-file input counts as one event" in output
    assert "1 4 0 (0.0%) 4 (100.0%)" in " ".join(output.split())
    assert "Ada" not in output and "Bo" not in output
    assert main(["check", str(path), "--by-activity", "--as-of", "2025-06-02"]) == 0
    early = capsys.readouterr().out
    assert "1 4 4 (100.0%) 0 (0.0%)" in " ".join(early.split())
    assert "Ada" not in early and "Bo" not in early
