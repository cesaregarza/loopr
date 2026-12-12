from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

from loopr.cli import main
from loopr._version import __version__


def test_cli_rank_writes_csv_output(
    single_match_neutral_tables,
    tmp_path: Path,
):
    matches_path = tmp_path / "matches.csv"
    participants_path = tmp_path / "participants.csv"
    appearances_path = tmp_path / "appearances.csv"
    output_path = tmp_path / "rankings.csv"

    single_match_neutral_tables["matches"].write_csv(matches_path)
    single_match_neutral_tables["participants"].write_csv(participants_path)
    single_match_neutral_tables["appearances"].write_csv(appearances_path)

    exit_code = main(
        [
            "rank",
            "--matches",
            str(matches_path),
            "--participants",
            str(participants_path),
            "--appearances",
            str(appearances_path),
            "--output",
            str(output_path),
            "--now-ts",
            "1700000000",
        ]
    )

    assert exit_code == 0
    rankings = pl.read_csv(output_path)
    assert "entity_id" in rankings.columns
    assert "score" in rankings.columns
    assert rankings.height > 0


def test_cli_rank_prints_csv_to_stdout(
    single_match_neutral_tables,
    tmp_path: Path,
    capsys,
):
    matches_path = tmp_path / "matches.csv"
    participants_path = tmp_path / "participants.csv"

    single_match_neutral_tables["matches"].write_csv(matches_path)
    single_match_neutral_tables["participants"].write_csv(participants_path)

    exit_code = main(
        [
            "rank",
            "--matches",
            str(matches_path),
            "--participants",
            str(participants_path),
            "--now-ts",
            "1700000000",
        ]
    )

    assert exit_code == 0
    stdout = capsys.readouterr().out
    assert "entity_id" in stdout
    assert "score" in stdout


def test_cli_rank_writes_parquet_output(
    single_match_neutral_tables,
    tmp_path: Path,
):
    matches_path = tmp_path / "matches.parquet"
    participants_path = tmp_path / "participants.parquet"
    appearances_path = tmp_path / "appearances.parquet"
    output_path = tmp_path / "rankings.parquet"

    single_match_neutral_tables["matches"].write_parquet(matches_path)
    single_match_neutral_tables["participants"].write_parquet(participants_path)
    single_match_neutral_tables["appearances"].write_parquet(appearances_path)

    exit_code = main(
        [
            "rank",
            "--matches",
            str(matches_path),
            "--participants",
            str(participants_path),
            "--appearances",
            str(appearances_path),
            "--output",
            str(output_path),
            "--now-ts",
            "1700000000",
        ]
    )

    assert exit_code == 0
    rankings = pl.read_parquet(output_path)
    assert "entity_id" in rankings.columns
    assert "score" in rankings.columns


def test_cli_rank_reports_bad_output_suffix(
    single_match_neutral_tables,
    tmp_path: Path,
    capsys,
):
    matches_path = tmp_path / "matches.csv"
    participants_path = tmp_path / "participants.csv"

    single_match_neutral_tables["matches"].write_csv(matches_path)
    single_match_neutral_tables["participants"].write_csv(participants_path)

    exit_code = main(
        [
            "rank",
            "--matches",
            str(matches_path),
            "--participants",
            str(participants_path),
            "--output",
            str(tmp_path / "rankings.txt"),
        ]
    )

    assert exit_code == 2
    assert "Unsupported output format" in capsys.readouterr().err


def test_cli_rank_reports_missing_input_file(tmp_path: Path, capsys):
    participants_path = tmp_path / "participants.csv"
    pl.DataFrame(
        {
            "event_id": [1],
            "group_id": [10],
            "entity_id": [1],
        }
    ).write_csv(participants_path)

    exit_code = main(
        [
            "rank",
            "--matches",
            str(tmp_path / "missing.csv"),
            "--participants",
            str(participants_path),
        ]
    )

    assert exit_code == 2
    assert "No such file or directory" in capsys.readouterr().err


def test_cli_rank_reports_missing_match_column(tmp_path: Path, capsys):
    matches = tmp_path / "matches.csv"
    participants = tmp_path / "participants.csv"
    matches.write_text("event_id,match_id,winner_id\n1,10,100\n")
    participants.write_text("event_id,group_id,entity_id\n1,100,42\n1,200,7\n")

    exit_code = main(
        ["rank", "--matches", str(matches), "--participants", str(participants)]
    )

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "matches is missing required columns: loser_id" in captured.err
    assert captured.out == ""


def test_cli_version_reports_package_version(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])

    assert excinfo.value.code == 0
    assert f"loopr {__version__}" in capsys.readouterr().out


def test_cli_rank_warns_and_keeps_largest_component(
    tmp_path: Path,
    capsys,
):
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
    matches_path = tmp_path / "matches.csv"
    participants_path = tmp_path / "participants.csv"
    output_path = tmp_path / "rankings.csv"
    matches.write_csv(matches_path)
    participants.write_csv(participants_path)

    with pytest.warns(UserWarning, match="disconnected components"):
        exit_code = main(
            [
                "rank",
                "--matches",
                str(matches_path),
                "--participants",
                str(participants_path),
                "--output",
                str(output_path),
                "--now-ts",
                "1700000000",
            ]
        )

    assert exit_code == 0
    rankings = pl.read_csv(output_path)
    assert set(rankings["entity_id"].to_list()) == {1, 2}

def test_cli_lineup_method(single_match_neutral_tables, tmp_path):
    tables = single_match_neutral_tables
    for key in ("matches", "participants", "appearances"):
        tables[key].write_csv(tmp_path / f"{key}.csv")
    args = ["rank", "--method", "lineup", "--now-ts", "1700000000"]
    for key in ("matches", "participants", "appearances"):
        args.extend(["--" + key, str(tmp_path / f"{key}.csv")])
    output = tmp_path / "lineup.csv"
    assert main([*args, "--output", str(output)]) == 0
    ranked = pl.read_csv(output)
    assert ranked.columns == ["player_rank", "entity_id", "score", "exposure"]
    assert ranked["score"].is_sorted(descending=True)


def test_check_summary_json_excludes_player_names_and_group_members(tmp_path, capsys):
    games = tmp_path / "private.csv"
    games.write_text("winners,losers\nWillow|Pine,Orchid|Fern\n")
    args = ["check", str(games), "--by-activity", "--summary-json"]
    assert main(args) == 0
    output = capsys.readouterr().out
    assert all(name not in output for name in ("Willow", "Pine", "Orchid", "Fern"))
    summary = json.loads(output)
    assert set(summary) == {"overall_status", "checks", "metrics", "activity"}
    assert summary["overall_status"] == "usable_with_caution"
    assert summary["checks"]["individual_separation"] == "warn"
    assert summary["metrics"]["inseparable_group_count"] == 2
    assert summary["metrics"]["inseparable_player_count"] == 4
    assert summary["activity"][-1] == {
        "events": "All", "players": 4, "inseparable": 4, "one_or_two_apart": 0
    }
    with pytest.raises(SystemExit) as exc:
        main([*args, "--show-groups"])
    assert exc.value.code == 2


def test_check_summary_json_excludes_ids_even_when_checks_fail(tmp_path, capsys):
    results = tmp_path / "results.csv"
    rosters = tmp_path / "rosters.csv"
    results.write_text("event_id,match_id,winner_id,loser_id\n83127,91572,40,41\n")
    rosters.write_text("event_id,group_id,entity_id\n83127,40,81355\n")
    args = ["check", "--matches", str(results), "--participants", str(rosters)]
    assert main(args) == 1
    assert "91572/83127" in capsys.readouterr().out
    assert main([*args, "--summary-json"]) == 1
    output = capsys.readouterr().out
    assert all(key not in output for key in ("91572", "83127", "81355", "detail"))
    summary = json.loads(output)
    assert summary["overall_status"] == "poor_fit"
    assert summary["checks"]["team_rosters"] == "fail"
    assert summary["activity"] is None
