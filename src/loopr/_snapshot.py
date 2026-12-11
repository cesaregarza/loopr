"""Point-in-time filtering shared by rankings and dataset checks."""

from __future__ import annotations

import math
from datetime import date, datetime, timezone

import polars as pl


def timestamp(value: float | str, label: str = "as_of") -> float:
    """Parse a finite Unix timestamp or YYYY-MM-DD at midnight UTC."""
    try:
        if isinstance(value, bool):
            raise ValueError
        if isinstance(value, str) and len(value) == 10 and value[4] == "-":
            day = date.fromisoformat(value)
            return datetime(
                day.year, day.month, day.day, tzinfo=timezone.utc
            ).timestamp()
        seconds = float(value)
        if math.isfinite(seconds):
            return seconds
    except (ValueError, TypeError, OverflowError):
        pass
    raise ValueError(f"{label} must be YYYY-MM-DD or finite Unix seconds.")


def before(
    matches: pl.DataFrame,
    participants: pl.DataFrame,
    appearances: pl.DataFrame | None,
    cutoff: float,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame | None]:
    """Restrict all three normalized tables before any graph or strength fit."""
    valid = (
        pl.col("winner_team_id").is_not_null() & pl.col("loser_team_id").is_not_null()
    )
    if "is_bye" in matches.columns:
        valid &= ~pl.col("is_bye").fill_null(False)
    games = matches.filter(valid)
    times = [
        pl.col(k).cast(pl.Float64)
        for k in ("last_game_finished_at", "match_created_at")
        if k in games.columns
    ]
    if not times:
        raise ValueError("as_of requires completed_at or created_at in Unix seconds.")
    # Also feed the resolved timestamp to the event-strength pass, which has
    # legacy null handling different from the final score calculation.
    games = games.with_columns(pl.coalesce(times).alias("last_game_finished_at"))
    stamps = games["last_game_finished_at"]
    if stamps.null_count() or not stamps.is_finite().all():
        raise ValueError("as_of requires a finite timestamp for every decided match.")
    keys = ["tournament_id", "match_id"]
    if appearances is not None and not appearances.is_empty():
        # A later result reusing the very same key would leak appearances
        # through the semi-join, even if we excluded the result itself.
        ids = games.select(keys)
        if any(ids.null_count().row(0)) or ids.is_duplicated().any():
            raise ValueError(
                "Appearances require a unique (event_id, match_id) per decided match."
            )
    games = games.filter(pl.col("last_game_finished_at") < cutoff)
    if games.is_empty():
        raise ValueError("No decided matches before as_of.")

    groups = pl.concat(
        [
            games.select("tournament_id", pl.col(side).alias("team_id"))
            for side in ("winner_team_id", "loser_team_id")
        ]
    ).unique()
    rosters = participants.join(groups, on=["tournament_id", "team_id"], how="semi")
    if "roster_created_at" in rosters.columns:
        rosters = rosters.filter(pl.col("roster_created_at").cast(pl.Float64) < cutoff)
    if appearances is not None:
        appearances = appearances.join(games.select(keys), on=keys, how="semi")
    return games, rosters, appearances
