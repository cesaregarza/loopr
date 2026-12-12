"""Small CSV/parquet-first CLI for LOOPR."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import polars as pl

from loopr._version import __version__
from loopr.api import rank_entities
from loopr.fit import DatasetFitReport, assess_dataset_fit
from loopr.players import _named_board, _player_tables


def _read_table(path: Path) -> pl.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pl.read_csv(path)
    if suffix == ".parquet":
        return pl.read_parquet(path)
    raise ValueError(f"Unsupported input format for {path}. Use .csv or .parquet.")


def _write_table(frame: pl.DataFrame, path: Path) -> None:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        frame.write_csv(path)
        return
    if suffix == ".parquet":
        frame.write_parquet(path)
        return
    raise ValueError(f"Unsupported output format for {path}. Use .csv or .parquet.")


def _read_games(path: Path):
    """Keep CSV player keys as text, including leading zeroes."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        headers = reader.fieldnames or []
        if set(headers) not in (
            {"winners", "losers"},
            {"date", "winners", "losers"},
        ) or len(headers) != len(set(headers)):
            raise ValueError("Expected CSV columns winners,losers and optional date.")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(
                    f"Wrong number of fields on CSV line {reader.line_num}."
                )
            sides = tuple(
                [name.strip() for name in row[k].split("|")]
                for k in ("winners", "losers")
            )
            yield (*sides, row["date"]) if "date" in row else sides


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="loopr",
        description="Rank individual players from team results.",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    rank = commands.add_parser("rank", help="Build a player leaderboard.")
    check = commands.add_parser(
        "check", help="Check whether results can distinguish individual players."
    )
    check.add_argument(
        "--by-activity",
        action="store_true",
        help="Break down teammate separation by the number of events played.",
    )
    detail = check.add_mutually_exclusive_group()
    detail.add_argument(
        "--summary-json",
        action="store_true",
        help="Write aggregate checks to stdout without names, IDs or sample rows.",
    )
    detail.add_argument(
        "--show-groups",
        action="store_true",
        help="List teammates who always appeared on the same side.",
    )
    demo = commands.add_parser("demo", help="Rank the built-in four-tournament league.")
    for command in (rank, check):
        source = command.add_mutually_exclusive_group(required=True)
        source.add_argument(
            "games",
            nargs="?",
            type=Path,
            help="CSV with winners,losers and optional date.",
        )
        source.add_argument(
            "--matches", type=Path, help="Event results CSV or Parquet."
        )
        command.add_argument(
            "--participants", type=Path, help="Registered event rosters."
        )
        command.add_argument(
            "--appearances", type=Path, help="Players fielded in each match."
        )
        time = command.add_mutually_exclusive_group()
        time.add_argument(
            "--as-of", help="Use only games before this UTC date or Unix timestamp."
        )
        if command is rank:
            time.add_argument(
                "--now-ts", type=float, help="Decay reference only, in Unix seconds."
            )
    rank.add_argument(
        "--component-policy",
        choices=["keep_largest", "allow", "error"],
        default="keep_largest",
        help="How to handle disconnected comparison graphs.",
    )
    for command in (rank, demo):
        command.add_argument(
            "--method", choices=["pagerank", "lineup"], default="pagerank"
        )
        command.add_argument(
            "--ties",
            choices=["min", "ordinal"],
            default="min",
            help="Share ranks for equal scores or number rows sequentially.",
        )
        command.add_argument(
            "--output",
            type=Path,
            help="CSV or Parquet path. Defaults to CSV on stdout.",
        )
    return parser


def _print_suitability(
    report: DatasetFitReport, show_groups: bool, names: pl.DataFrame | None
) -> None:
    metrics = report.metrics
    players = metrics["player_count"]
    connected = metrics["entity_graph_largest_component_size"] or 0
    typical = metrics["median_teammates"]
    coverage = f"{connected:,} ({connected / players:.1%})" if players else "n/a"
    print("\nIndividual ranking suitability")
    for label, value in (
        ("Players", f"{players:,}"),
        ("Matches", f"{metrics['resolved_match_count']:,}"),
        ("Connected players", coverage),
        ("Unique lineups", f"{metrics['unique_lineup_count']:,}"),
        ("Median teammates", f"{typical:g}" if typical is not None else "n/a"),
        ("Inseparable players", f"{metrics['inseparable_player_count']:,}"),
        ("Inseparable groups", f"{len(report.inseparable_groups):,}"),
        ("Excluded players", f"{metrics['excluded_player_count']:,}"),
    ):
        print(f"  {label:<21} {value:>14}")
    if metrics["excluded_player_count"]:
        print(
            "Excluded players are outside the main group before decay and event weighting."
        )
    if report.activity is not None:
        print("\nFewest matches apart from a teammate")
        if names is not None:
            print("Single-file input counts as one event, even across dates.")
        print(f"  {'Events':<8} {'Players':>9} {'0 apart':>17} {'1-2 apart':>17}")
        only_one_band = 0 in report.activity["players"]
        for label, total, zero, few in report.activity.iter_rows():
            if not total or (label == "All" and only_one_band):
                continue
            exact = f"{zero:,} ({zero / total:.1%})"
            near = f"{few:,} ({few / total:.1%})"
            print(f"  {label:<8} {total:>9,} {exact:>17} {near:>17}")
    if report.inseparable_groups:
        if show_groups:
            labels = dict(names.iter_rows()) if names is not None else {}
            print("\nInseparable groups")
            for group in report.inseparable_groups:
                print("  " + ", ".join(repr(labels.get(i, i)) for i in group))
        else:
            print("Use --show-groups to list the inseparable teammates.")
    print()


def _check(
    matches,
    participants,
    appearances,
    *,
    show_groups: bool,
    summary_json: bool,
    by_activity: bool,
    names=None,
    as_of=None,
) -> int:
    report = assess_dataset_fit(
        matches, participants, appearances, as_of=as_of, by_activity=by_activity
    )
    if summary_json:
        print(json.dumps(report.to_summary_dict(), indent=2, allow_nan=False))
    else:
        print(report.overall_status)
        _print_suitability(report, show_groups, names)
        for item in report.checks:
            print(f"[{item.status}] {item.name}: {item.detail}")
    return int(report.overall_status == "poor_fit")


def _demo(method: str, tie_method: str) -> pl.DataFrame:
    from loopr.example_data import build_quickstart_frames

    data = build_quickstart_frames()
    board = rank_entities(
        data["matches"],
        data["participants"],
        appearances=data["appearances"],
        now_ts=data["matches"]["completed_at"].max(),
        method=method,
        tie_method=tie_method,
    )
    return _named_board(
        board, data["entities"].rename({"entity_name": "player"}), data["appearances"]
    )


def _run(args: argparse.Namespace) -> int:
    if args.command == "demo":
        board = _demo(args.method, args.ties)
    elif args.games is not None:
        if args.participants or args.appearances:
            raise ValueError(
                "Use --participants and --appearances only with --matches."
            )
        tables = _player_tables(
            _read_games(args.games),
            as_of=args.as_of,
            now_ts=getattr(args, "now_ts", None),
        )
        if args.command == "check":
            return _check(
                tables.matches,
                tables.participants,
                tables.appearances,
                show_groups=args.show_groups,
                summary_json=args.summary_json,
                by_activity=args.by_activity,
                names=tables.names,
            )
        board = tables.rank(
            component_policy=args.component_policy,
            method=args.method,
            tie_method=args.ties,
        )
    else:
        if args.participants is None:
            raise ValueError("--matches requires --participants.")
        matches = _read_table(args.matches)
        participants = _read_table(args.participants)
        appearances = _read_table(args.appearances) if args.appearances else None
        if args.command == "check":
            return _check(
                matches,
                participants,
                appearances,
                as_of=args.as_of,
                show_groups=args.show_groups,
                summary_json=args.summary_json,
                by_activity=args.by_activity,
            )
        board = rank_entities(
            matches,
            participants,
            appearances=appearances,
            as_of=args.as_of,
            now_ts=args.now_ts,
            component_policy=args.component_policy,
            method=args.method,
            tie_method=args.ties,
        )
    if args.output is None:
        sys.stdout.write(board.write_csv())
    else:
        _write_table(board, args.output)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return _run(args)
    except (OSError, ValueError, csv.Error, pl.exceptions.PolarsError) as exc:
        sys.stderr.write(f"{parser.prog}: error: {exc}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
