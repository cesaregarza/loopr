"""Small stable public helpers for one-shot ranking workflows."""

from __future__ import annotations

import warnings

import polars as pl

from loopr.algorithms import LOOPREngine
from loopr.core import Clock, ExposureLogOddsConfig


def rank_entities(
    matches: pl.DataFrame,
    participants: pl.DataFrame,
    *,
    appearances: pl.DataFrame | None = None,
    config: ExposureLogOddsConfig | None = None,
    now_ts: float | None = None,
    clock: Clock | None = None,
    as_of: float | str | None = None,
    tie_method: str = "min",
    tournament_influence: dict[int, float] | None = None,
    component_policy: str = "keep_largest",
    include_teammate_score: bool = False,
    method: str = "pagerank",
) -> pl.DataFrame:
    """Rank entities from neutral-schema input tables.

    This is the recommended one-shot public entrypoint when you already have
    `matches`, `participants`, and optional `appearances` tables. It constructs
    a default `LOOPREngine`, runs the ranking workflow, and returns a rankings
    dataframe keyed by `entity_id`. Set `include_teammate_score=True` for an
    additional `teammate_log_score` based on repeated lineup appearances.
    With `method="lineup"`, fit whole-lineup contrasts and return
    `player_rank`, `entity_id`, `score` and `exposure`.

    `as_of` takes a UTC date or Unix seconds. It excludes matches at or after
    that instant and sets the decay clock. `now_ts` alone never filters.
    Equal scores share the best rank by default. For sequential row numbers
    pass `tie_method="ordinal"`.

    Use `LOOPREngine` directly when you need engine state, diagnostics, or
    leave-one-match-out analysis after ranking.
    """

    engine = LOOPREngine(config=config, now_ts=now_ts, clock=clock, as_of=as_of)
    rankings = engine.rank_entities(
        matches,
        participants,
        tournament_influence,
        appearances=appearances,
        component_policy=component_policy,
        include_teammate_score=include_teammate_score,
        method=method,
        tie_method=tie_method,
    )
    report = engine.last_connectivity_report or {}
    warning_message = report.get("warning_message")
    if warning_message:
        warnings.warn(warning_message, stacklevel=2)
    return rankings
