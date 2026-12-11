"""Convert the published SendouQ match export to the diagnostic's neutral tables."""

import argparse
from pathlib import Path

import polars as pl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Directory containing the published Parquet tables.",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--february-votes",
        type=Path,
        help="Optional recovered votes CSV with round, user_id, tier, suggested and outcome.",
    )
    args = parser.parse_args()
    games = pl.read_parquet(args.source / "resolved_matches.parquet")
    rosters = pl.read_parquet(
        args.source / "players.parquet",
        columns=["tournament_id", "team_id", "user_id", "roster_created_at"],
    )
    args.out.mkdir(parents=True, exist_ok=True)
    matches = games.select(
        pl.col("tournament_id").alias("event_id"),
        "match_id",
        pl.col("winner_team_id").alias("winner_id"),
        pl.col("loser_team_id").alias("loser_id"),
        pl.col("ts").cast(pl.Int64).alias("completed_at"),
    )
    matches.write_parquet(args.out / "matches.parquet")
    rosters = rosters.rename(
        {"tournament_id": "event_id", "team_id": "group_id", "user_id": "entity_id"}
    ).drop_nulls()
    rosters.write_parquet(args.out / "participants.parquet")
    explicit = games.filter(pl.col("lineup_source") == "appearance_both")
    sides = [
        explicit.select(
            pl.col("tournament_id").alias("event_id"),
            "match_id",
            pl.col(team).alias("group_id"),
            pl.col(side).alias("entity_id"),
        ).explode("entity_id")
        for team, side in (("winner_team_id", "winners"), ("loser_team_id", "losers"))
    ]
    pl.concat(sides).write_parquet(args.out / "appearances.parquet")

    # Only keep evaluation columns. The official November sample was already filtered for activity.
    stratum = pl.concat_str(["tier", "suggested"], separator="/").alias("stratum")
    november = pl.read_parquet(args.source / "plus_common_candidates.parquet")
    november.select(
        pl.col("player_id").alias("entity_id"),
        "passed",
        stratum,
        pl.col("ordinal").alias("baseline_score"),
    ).write_csv(args.out / "november-labels.csv")
    if args.february_votes:
        # January 29 is the first day after the archive ends. Freeze activity at that same time.
        cutoff = 1769644800
        recent = (
            matches.filter(
                (pl.col("completed_at") >= cutoff - 90 * 86400) & (pl.col("completed_at") < cutoff)
            )
            .select("event_id")
            .unique()
        )
        active = (
            rosters.filter(pl.col("roster_created_at") < cutoff)
            .join(recent, on="event_id", how="semi")
            .select("entity_id")
            .unique()
        )
        votes = pl.read_csv(args.february_votes).filter(pl.col("round") == "2026-02")
        if not set(votes["outcome"].unique()) <= {"pass", "fail"}:
            raise ValueError("Unrecognized February vote outcome.")
        votes.select(
            pl.col("user_id").alias("entity_id"),
            (pl.col("outcome") == "pass").cast(pl.Int8).alias("passed"),
            stratum,
        ).join(active, on="entity_id", how="semi").write_csv(args.out / "february-labels.csv")


if __name__ == "__main__":
    main()
