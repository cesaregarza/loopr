"""Public examples and failure modes for the single-competition interface."""

from datetime import datetime, timezone

import polars as pl
import pytest

from loopr import assess_dataset_fit, rank_entities, rank_players
from loopr.cli import main
from loopr.players import _player_tables

GAMES = [
    (["Alice", "Bob"], ["Charlie", "Dave"]),
    (["Alice", "Charlie"], ["Bob", "Dave"]),
    (["Alice", "Dave"], ["Bob", "Charlie"]),
]


@pytest.mark.parametrize("method", ["pagerank", "lineup"])
def test_compact_matches_explicit_tables(method):
    # Independent encoding of three distinct 2v2 partitions in one event.
    matches = pl.DataFrame(
        {
            "event_id": [1] * 3,
            "match_id": [1, 2, 3],
            "winner_id": [1, 3, 5],
            "loser_id": [2, 4, 6],
        }
    )
    rosters = pl.DataFrame(
        {
            "event_id": [1] * 12,
            "group_id": [i for i in range(1, 7) for _ in range(2)],
            "entity_id": [1, 2, 3, 4, 1, 3, 2, 4, 1, 4, 2, 3],
        }
    )
    expected = rank_entities(matches, rosters, now_ts=100, method=method)
    got = rank_players(iter(GAMES), now_ts=100, method=method)
    assert got.columns == ["player_rank", "player", "score", "matches"]
    assert got["matches"].to_list() == [3] * 4
    assert got["player"][0] == "Alice"
    assert got["score"].to_list() == pytest.approx(expected["score"].to_list())
    tables = _player_tables(GAMES)
    report = assess_dataset_fit(tables.matches, tables.participants, tables.appearances)
    assert report.overall_status == "good_fit"


@pytest.mark.parametrize("method", ["pagerank", "lineup"])
def test_ties_and_ids(method):
    match = [([2, 1], [4, 3])]
    result = rank_players(match, method=method)
    assert result["player"].to_list() == [1, 2, 3, 4]
    assert result["player_rank"].to_list() == [1, 1, 3, 3]
    legacy = rank_players(match, method=method, tie_method="ordinal")
    assert legacy["player_rank"].to_list() == [1, 2, 3, 4]
    assert legacy["score"].to_list() == pytest.approx(result["score"].to_list())


@pytest.mark.parametrize(
    "games, message",
    [
        ([], "No games"),
        ([("a", "b")], "nonempty"),
        ([(["A"], [])], "nonempty"),
        ([(["a", "a"], ["z"])], "only once"),
        ([(["A"], ["A"])], "only once"),
        ([([" "], ["B"])], "nonempty"),
        ([(["A"], [2])], "all string"),
        ([([True], [2])], "integer"),
        ([(["A"], ["B"], "2025-02-30")], "date"),
        ([(["A"], ["B"], float("inf"))], "date"),
        ([GAMES[0], (*GAMES[1], 100)], "dates for every"),
        ([(["a"],)], "Game 1"),
    ],
)
def test_input_errors(games, message):
    with pytest.raises(ValueError, match=message):
        rank_players(games)


def test_changing_rosters_and_dates():
    start = datetime(2025, 1, 1, tzinfo=timezone.utc).timestamp()
    games = [
        (*GAMES[0], "2025-01-01"),
        (*GAMES[1], start + 60),
        (["Future"], ["Alice"], "2025-01-02"),
    ]
    early = rank_players(games, as_of="2025-01-02")
    manual = rank_players(games[:2], now_ts=start + 86400)
    assert set(early["player"]) == {"Alice", "Bob", "Charlie", "Dave"}
    assert early.sort("player")["score"].to_list() == pytest.approx(
        manual.sort("player")["score"].to_list()
    )
    assert rank_players(games)["score"].to_list() == pytest.approx(
        rank_players(games, now_ts=start + 86400)["score"].to_list()
    )
    with pytest.raises(ValueError, match="before"):
        rank_players(games, as_of=start)
    with pytest.raises(ValueError, match="every game"):
        rank_players(GAMES, as_of=start)
    with pytest.raises(ValueError, match="now_ts"):
        rank_players(games, as_of=start, now_ts=start)


def test_rebuilding_can_revise_a_previous_opponents_score():
    first = [
        (["Nova", "Kai", "Bo"], ["Ada", "Sol", "Rio"]),
        (["Ada", "Bo", "Rio"], ["Kai", "Sol", "Eli"]),
        (["Eli", "Kai", "Rio"], ["Bo", "Ada", "Sol"]),
    ]
    later = [
        (["Nova", "Sol", "Eli"], ["Kai", "Bo", "Rio"]),
        (["Nova", "Kai", "Rio"], ["Sol", "Eli", "Bo"]),
        (["Nova", "Bo", "Eli"], ["Kai", "Sol", "Rio"]),
    ]

    def ada(history):
        board = rank_players(history, now_ts=1_700_000_000)
        row = board.filter(pl.col("player") == "Ada").row(0, named=True)
        assert row["matches"] == 3
        return row["score"]

    assert ada(first + later) > ada(first) > ada(first + [(b, a) for a, b in later])


def test_demo_and_check(tmp_path, capsys):
    assert main(["demo"]) == 0
    assert capsys.readouterr().out.startswith(
        "player_rank,player,score,matches\n1,Jett,"
    )
    output = tmp_path / "demo.parquet"
    assert main(["demo", "--method", "lineup", "--output", str(output)]) == 0
    assert pl.read_parquet(output).height == 20
    source = tmp_path / "games.csv"
    source.write_text(
        "date,winners,losers\n2025-01-01,001| B ,C|D\n2025-01-02,E|F,G|H\n"
    )
    assert main(["check", str(source)]) == 1
    disconnected = capsys.readouterr().out
    assert "poor_fit" in disconnected
    assert "Excluded players 4" in " ".join(disconnected.split())
    assert "--show-groups" in disconnected
    assert main(["check", str(source), "--as-of", "2025-01-02", "--show-groups"]) == 0
    output = capsys.readouterr().out
    assert output.startswith("usable_with_caution")
    assert "'001', 'B'" in output and "'C', 'D'" in output
    assert "'E'" not in output
    summary = " ".join(output.split())
    assert "Connected players 4 (100.0%)" in summary
    assert "Inseparable players 4" in summary
    assert "Inseparable groups 2" in summary
    assert "Excluded players 0" in summary
    assert main(["rank", str(source), "--as-of", "2025-01-02"]) == 0
    rows = capsys.readouterr().out.splitlines()
    assert len(rows) == 5
    assert [r.split(",")[1] for r in rows[1:]] == ["001", "B", "C", "D"]


def test_csv_errors(tmp_path, capsys):
    path = tmp_path / "league.csv"
    for contents, expected in [
        ("winners,wrong\nA,B", "columns"),
        ("winners,losers\nA,B,C", "line 2"),
        ("winners,losers\nA||B,C", "nonempty"),
        ("winners,losers\nA,A", "only once"),
    ]:
        path.write_text(contents)
        assert main(["rank", str(path)]) == 2
        assert expected in capsys.readouterr().err
    assert main(["rank", str(path), "--participants", str(path)]) == 2
    assert main(["rank", "--matches", str(path)]) == 2
    with pytest.raises(SystemExit):
        main(["rank", str(path), "--matches", str(path)])


def test_check_group_ids_with_event_files(
    single_match_neutral_tables, tmp_path, capsys
):
    args = ["check", "--show-groups"]
    for key, table in single_match_neutral_tables.items():
        path = tmp_path / (key + ".parquet")
        table.write_parquet(path)
        args.extend(["--" + key, str(path)])
    assert main(args) == 0
    output = capsys.readouterr().out
    assert "Inseparable groups\n  1, 2\n  5, 6\n" in output
    assert "[warn] individual_separation" in output
