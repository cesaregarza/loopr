"""Adapt ordinary winner/loser records to the same public ranking engine."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import polars as pl

from loopr._snapshot import timestamp
from loopr.api import rank_entities
from loopr.core import ExposureLogOddsConfig

Player = str | int
Side = Sequence[Player]
Game = tuple[Side, Side] | tuple[Side, Side, float | str]


@dataclass
class _PlayerTables:
    matches: pl.DataFrame
    participants: pl.DataFrame
    appearances: pl.DataFrame
    names: pl.DataFrame
    reference: float | None

    def rank(self, **options) -> pl.DataFrame:
        board = rank_entities(
            self.matches,
            self.participants,
            appearances=self.appearances,
            now_ts=self.reference,
            **options,
        )
        return _named_board(board, self.names, self.appearances)


def _named_board(board, names, appearances) -> pl.DataFrame:
    counts = appearances.group_by("entity_id").len().rename({"len": "matches"})
    return (
        board.join(names, on="entity_id")
        .join(counts, on="entity_id")
        .sort(["player_rank", "player"])
        .select("player_rank", "player", "score", "matches")
    )


def _lineup(side: Side, index: int) -> tuple[Player, ...]:
    if isinstance(side, (str, bytes)) or not isinstance(side, Sequence) or not side:
        raise ValueError(f"Game {index} needs a nonempty list of players on each side.")
    for player in side:
        if type(player) not in (int, str) or (
            isinstance(player, str) and not player.strip()
        ):
            raise ValueError(f"Game {index}: use nonempty player names or integer IDs.")
        if isinstance(player, int) and not -(2**63) <= player < 2**63:
            raise ValueError(
                f"Game {index}: use strings for IDs outside signed 64-bit range."
            )
    return tuple(side)


def _player_tables(
    games: Iterable[Game],
    *,
    as_of: float | str | None = None,
    now_ts: float | None = None,
) -> _PlayerTables:
    if as_of is not None and now_ts is not None:
        raise ValueError("as_of sets the decay clock. Omit now_ts.")
    cutoff = timestamp(as_of) if as_of is not None else None
    rows, rosters, played = [], {}, []
    names = set()
    dated = None
    for i, game in enumerate(games, start=1):
        if not isinstance(game, (list, tuple)) or len(game) not in (2, 3):
            raise ValueError(
                f"Game {i}: expected (winners, losers) with an optional date."
            )
        has_date = len(game) == 3
        if dated is not None and dated != has_date:
            raise ValueError("Supply dates for every game or omit them all.")
        dated = has_date
        when = timestamp(game[2], f"Game {i} date") if dated else None
        if cutoff is not None:
            if when is None:
                raise ValueError("as_of requires a date on every game.")
            if when >= cutoff:
                continue
        winners, losers = _lineup(game[0], i), _lineup(game[1], i)
        players = winners + losers
        if len(set(players)) != len(players):
            raise ValueError(f"Game {i}: a player can appear only once in a game.")
        names.update(players)
        groups = []
        for side in (winners, losers):
            group = rosters.setdefault(frozenset(side), len(rosters) + 1)
            groups.append(group)
            played.extend((i, group, player) for player in side)
        rows.append((1, i, *groups, when))

    if not rows:
        raise ValueError(
            "No games before as_of." if cutoff is not None else "No games supplied."
        )
    if len({type(player) for player in names}) != 1:
        raise ValueError("Use all string names or all integer player IDs.")
    ids = {player: i for i, player in enumerate(sorted(names), start=1)}
    matches = pl.DataFrame(
        rows,
        orient="row",
        schema=["event_id", "match_id", "winner_id", "loser_id", "completed_at"],
    )
    if not dated:
        matches = matches.drop("completed_at")
    reference = cutoff if cutoff is not None else now_ts
    if dated and reference is None:
        reference = matches["completed_at"].max()
    return _PlayerTables(
        matches=matches,
        participants=pl.DataFrame(
            [(1, g, ids[p]) for lineup, g in rosters.items() for p in sorted(lineup)],
            schema=["event_id", "group_id", "entity_id"],
            orient="row",
        ),
        appearances=pl.DataFrame(
            [(1, game, group, ids[p]) for game, group, p in played],
            schema=["event_id", "match_id", "group_id", "entity_id"],
            orient="row",
        ),
        names=pl.DataFrame({"entity_id": list(ids.values()), "player": list(ids)}),
        reference=reference,
    )


def rank_players(
    games: Iterable[Game],
    *,
    method: str = "pagerank",
    config: ExposureLogOddsConfig | None = None,
    component_policy: str = "keep_largest",
    tie_method: str = "min",
    as_of: float | str | None = None,
    now_ts: float | None = None,
) -> pl.DataFrame:
    """Rank a single competition from (winners, losers[, date]) records.

    Each side is a list of names or integer IDs. Use the same identifier type
    throughout. Dates are YYYY-MM-DD (UTC) or Unix seconds. Dated games are
    weighted as of the last game unless now_ts or an exclusive as_of is given.
    Undated games receive equal recency. Use rank_entities for distinct events.

    Return player_rank, player, score and match count in descending score order.
    """
    tables = _player_tables(games, as_of=as_of, now_ts=now_ts)
    return tables.rank(
        method=method,
        config=config,
        component_policy=component_policy,
        tie_method=tie_method,
    )
