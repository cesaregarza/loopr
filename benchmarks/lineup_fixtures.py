"""Deterministic fixtures for the whole-lineup ranking benchmark."""

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from datetime import date, datetime, timezone
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl
from scipy.special import expit
from scipy.stats import spearmanr

DAY = 86_400
START = 1_600_000_000


@dataclass(frozen=True)
class Match:
    ts: int
    event: int
    mid: int
    left: int
    right: int
    a: tuple
    b: tuple
    y: int


def fit_frames(history):
    matches, appearances = [], []
    for m in history:
        winner, loser = (m.left, m.right) if m.y else (m.right, m.left)
        matches.append((m.event, m.mid, winner, loser, m.ts))
        for gid, squad in ((m.left, m.a), (m.right, m.b)):
            appearances.extend((m.event, m.mid, gid, player) for player in squad)
    matches = pl.DataFrame(
        matches,
        orient="row",
        schema=["event_id", "match_id", "winner_id", "loser_id", "completed_at"],
    )
    apps = pl.DataFrame(
        appearances,
        orient="row",
        schema=["event_id", "match_id", "group_id", "entity_id"],
    )
    participants = (
        apps.select("event_id", "group_id", "entity_id")
        .unique()
        .sort("event_id", "group_id", "entity_id")
    )
    return matches, participants, apps


def synthetic_windows(rows):
    groups = defaultdict(list)
    for game in rows:
        if game.event >= 3:
            groups[game.event].append(game)
    for fold, target in sorted(groups.items()):
        cutoff = START + fold * 10 * DAY
        history = [m for m in rows if m.ts < cutoff]
        yield cutoff, fold, "cal" if fold < 6 else "test", history, target


def simulate_squads(seed):
    ability_rng, bonus_rng, schedule, outcome, coin = (
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(5)
    )
    abilities = ability_rng.standard_normal(64)
    bonus = bonus_rng.standard_normal(16)
    regimes = {name: [] for name in ("mixed", "random", "chemistry", "coin")}
    for t in range(960):
        day = t // 8
        n = 48 if day < 60 else 64
        group_a, group_b = schedule.choice(n // 4, size=2, replace=False)
        intact = np.r_[
            np.arange(4 * group_a, 4 * group_a + 4),
            np.arange(4 * group_b, 4 * group_b + 4),
        ]
        random = schedule.choice(n, size=8, replace=False)
        mixed = intact if schedule.random() < 0.75 else random
        u, flip = outcome.random(), int(coin.integers(2))
        for name, draws in (
            ("mixed", mixed),
            ("random", random),
            ("chemistry", mixed),
            ("coin", mixed),
        ):
            a, b = draws[:4], draws[4:]
            log_odds = (abilities[a].sum() - abilities[b].sum()) / 2
            if name == "chemistry":
                for sign, side in ((1, a), (-1, b)):
                    if (side // 4 == side[0] // 4).all():
                        log_odds += sign * bonus[side[0] // 4]
            y = flip if name == "coin" else int(u < expit(log_odds))
            regimes[name].append(
                Match(
                    START + day * DAY,
                    day // 10,
                    t,
                    1,
                    2,
                    tuple(map(int, a)),
                    tuple(map(int, b)),
                    y,
                )
            )
    weak_rng = np.random.default_rng(seed + 2_000_000)
    regimes["weakest"] = [
        replace(
            m,
            y=int(
                weak_rng.random()
                < expit(1.5 * (min(abilities[list(m.a)]) - min(abilities[list(m.b)])))
            ),
        )
        for m in regimes["mixed"]
    ]
    return regimes, abilities


def skill_metrics(scores, abilities):
    ids = np.array(sorted(scores))
    # Equal fitted scores may differ at machine precision across sparse traversals.
    values = np.array([round(scores[i], 12) for i in ids])
    rho = float(spearmanr(values, abilities[ids]).statistic)
    values = dict(zip(ids, values))
    agreements = []
    for squad in sorted(set(ids // 4)):
        for a, b in combinations((i for i in ids if i // 4 == squad), 2):
            diff = values[a] - values[b]
            agreements.append(
                0.5 if diff == 0 else float((diff > 0) == (abilities[a] > abilities[b]))
            )
    return rho, float(np.mean(agreements))


def delta_interval(differences, groups):
    # Bootstrapping units are complete synthetic schedules or complete real date windows.
    groups = np.asarray(groups)
    values = np.asarray(differences)
    unique = np.unique(groups)
    blocks = np.array(
        [(values[groups == g].sum(), np.count_nonzero(groups == g)) for g in unique]
    )
    rng = np.random.default_rng(20261209)
    sampled = blocks[rng.integers(len(unique), size=(5000, len(unique)))].sum(axis=1)
    return dict(
        delta=float(values.mean()),
        ci=np.quantile(sampled[:, 0] / sampled[:, 1], [0.025, 0.975]).tolist(),
    )


def read_ipl(archive):
    return read_cricket(archive, date(2021, 1, 1), date(2026, 1, 1))


def read_cricket(archive, start, end, season_start_month=1):
    """Return signed lineups in stable franchise order, only for decisive games."""
    rows, skipped = [], Counter()
    with ZipFile(archive) as files:
        for name in sorted(files.namelist()):
            if not name.endswith(".json"):
                continue
            record = json.loads(files.read(name))["info"]
            day = date.fromisoformat(record["dates"][0])
            if not start <= day < end:
                continue
            teams = sorted(record["teams"])
            if len(teams) != 2 or record["outcome"].get("winner") not in teams:
                skipped["no outright winner"] += 1
                continue
            players = record.get("players", {})
            if not all(players.get(t) for t in teams):
                skipped["empty lineup"] += 1
                continue
            people = record["registry"]["people"]
            squads = [tuple(int(people[p], 16) for p in players[t]) for t in teams]
            ids = [
                int.from_bytes(hashlib.sha256(t.encode()).digest()[:7], "big")
                for t in teams
            ]
            ts = int(
                datetime(day.year, day.month, day.day, tzinfo=timezone.utc).timestamp()
            )
            rows.append(
                Match(
                    ts,
                    day.year - int(day.month < season_start_month),
                    int(Path(name).stem),
                    *ids,
                    *squads,
                    int(record["outcome"]["winner"] == teams[0]),
                )
            )
    return sorted(rows, key=lambda m: (m.ts, m.mid)), dict(skipped)


def ipl_windows(rows):
    yield from cricket_windows(rows, date(2023, 1, 1), date(2024, 1, 1))


def cricket_windows(rows, calibration_start, test_start):
    targets = defaultdict(list)
    for m in rows:
        day = datetime.fromtimestamp(m.ts, timezone.utc)
        if day.date() >= calibration_start:
            cut = int(day.replace(day=1 if day.day < 16 else 16).timestamp())
            targets[cut].append(m)
    for cutoff, games in sorted(targets.items()):
        history = [m for m in rows if m.ts < cutoff]
        window_day = datetime.fromtimestamp(cutoff, timezone.utc).date()
        phase = "cal" if window_day < test_start else "test"
        yield cutoff, games[0].event, phase, history, games


def previous_rosters(history):
    latest = {}
    for m in sorted(history, key=lambda g: (g.ts, g.mid)):
        latest[m.left], latest[m.right] = m.a, m.b
    return latest
