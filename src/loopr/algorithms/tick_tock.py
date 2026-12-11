# === PATCH: Refactored TickTockEngine (parity to legacy tick–tock) ===

from __future__ import annotations

import math
import time

import numpy as np
import polars as pl

from loopr.algorithms._tick_matchups import TournamentMatchups
from loopr.core import (
    Clock,
    PageRankConfig,
    TickTockConfig,
    TickTockResult,
    UniformTeleport,
    VolumeInverseTeleport,
    WinsProportional,
    pagerank_from_adjacency,
)
from loopr.core.logging import get_logger
from loopr.core.preparation import prepare_weighted_matches
from loopr.schema import prepare_rank_inputs


class TickTockEngine:
    """
    Refactored Tick-Tock rating engine with legacy-compatible 'tock':
      - participants = players who actually appeared (via used teams)
      - id-keyed influence with prior fill, legacy aggregations
      - mean-normalize influences to 1.0
      - tight convergence default (1e-4)
    """

    def __init__(
        self,
        config: TickTockConfig | None = None,
        *,
        now_ts: float | None = None,
        clock: Clock | None = None,
    ):
        self.config = config or TickTockConfig()
        # enforce legacy-like tolerance if config left wide
        self._convergence_tol = min(self.config.convergence_tol, 1e-4)

        self.logger = get_logger(self.__class__.__name__)
        self.logger.info(
            f"TickTockEngine initialized: max_ticks={self.config.max_ticks}, "
            f"convergence_tol={self._convergence_tol}, "
            f"influence_method={self.config.influence_method}"
        )

        if clock is not None:
            self.clock = clock
        else:
            self.clock = Clock(
                now_timestamp=(now_ts if now_ts is not None else time.time())
            )

        # Teleport
        if self.config.teleport_mode == "uniform":
            self.teleport_strategy = UniformTeleport()
        else:
            self.teleport_strategy = VolumeInverseTeleport()

        self.smoothing_strategy = WinsProportional(
            gamma=self.config.engine.gamma,
            cap_ratio=self.config.engine.cap_ratio,
        )

        self.last_result: TickTockResult | None = None
        self.tournament_influence: dict[int, float] = {}

    # ------------------------------------------------------------------ public
    def _rank_internal(
        self,
        matches: pl.DataFrame,
        participants: pl.DataFrame,
        initial_influence: dict[int, float] | None = None,
    ) -> pl.DataFrame:
        start_time = time.time()

        # Initial S
        if initial_influence:
            self.tournament_influence = initial_influence.copy()
        else:
            tids = matches["tournament_id"].unique().to_list()
            self.tournament_influence = {int(t): 1.0 for t in tids}

        # Time decay and roster membership do not depend on tournament strength,
        # so they are prepared once. A zero strength exponent leaves only the
        # decay in each game's weight; every tick then applies its strengths.
        decayed = prepare_weighted_matches(
            matches,
            self.tournament_influence,
            self.clock.now,
            self.config.decay.decay_rate,
            0.0,
            legacy_timestamp_fill_after_influence=True,
        )
        matchups = TournamentMatchups(decayed.matches, participants)
        # Teleport depends on the fixed edge set, never on the weights.
        teleport = self.teleport_strategy(
            matchups.node_ids, matchups.edges, "loser_user_id"
        )

        tick_history, tock_history = [], []
        converged = False
        tick_result = None

        for it in range(self.config.max_ticks):
            self.logger.info(
                f"Tick-tock iteration {it + 1}/{self.config.max_ticks}"
            )

            tick_result = self._tick(matchups, teleport, self.tournament_influence)
            if tick_result["pagerank"].size == 0:
                self.logger.warning("No PageRank computed; breaking.")
                break

            tick_history.append(tick_result["pagerank"])

            # Legacy-compatible influence computation (id-keyed with prior)
            global_prior = float(np.quantile(tick_result["pagerank"], 0.05))
            new_infl = self._compute_tournament_influence_compat(
                tick_result["pagerank"],
                matchups.participant_index,
                method=self.config.influence_method,
                global_prior=global_prior,
            )

            # Mean-normalize to 1.0 (legacy)
            if new_infl:
                vals = np.array(list(new_infl.values()), dtype=float)
                mean_val = float(vals.mean())
                if mean_val > 0:
                    new_infl = {k: (v / mean_val) for k, v in new_infl.items()}

            tock_history.append(new_infl)

            # Convergence on post-normalization values
            keys = set(self.tournament_influence.keys()) | set(new_infl.keys())
            delta = sum(
                abs(
                    new_infl.get(k, 1.0) - self.tournament_influence.get(k, 1.0)
                )
                for k in keys
            ) / max(len(keys), 1)
            self.logger.info(f"  Tournament influence delta: {delta:.6f}")

            self.tournament_influence = new_infl
            if delta < self._convergence_tol:
                self.logger.info(
                    f"Tick-tock converged at iteration {it + 1} (delta={delta:.6f})"
                )
                converged = True
                break

        if not tick_result:
            return pl.DataFrame()

        # Retain last results
        self.last_result = TickTockResult(
            scores=tick_result["pagerank"],
            ids=tick_result["node_ids"],
            win_pagerank=tick_result["pagerank"],
            iterations=(it + 1),
            converged=converged,
            tournament_influence=self.tournament_influence,
            retrospective_strength=None,
            tick_history=tick_history,
            tock_history=tock_history,
            denominators=self._denominator_frame(matchups, tick_result),
        )

        out = pl.DataFrame(
            {
                "player_id": tick_result["node_ids"],
                "rating": tick_result["pagerank"],
            }
        )
        elapsed = time.time() - start_time
        self.logger.info("Tick-Tock ranking completed in %.2fs", elapsed)
        return out.sort("rating", descending=True)

    def rank_entities(
        self,
        matches: pl.DataFrame,
        participants: pl.DataFrame,
        initial_influence: dict[int, float] | None = None,
    ) -> pl.DataFrame:
        """Validate neutral inputs and return `entity_id` rankings."""
        inputs = prepare_rank_inputs(matches, participants)
        result = self._rank_internal(
            inputs.matches,
            inputs.participants,
            initial_influence,
        )
        if result.is_empty():
            return result
        return result.rename({"player_id": "entity_id", "rating": "score"})

    # ------------------------------------------------------------------ tick
    def _tick(
        self,
        matchups: TournamentMatchups,
        teleport: np.ndarray,
        tournament_influence: dict[int, float],
    ) -> dict:
        node_ids = matchups.node_ids
        rows, cols = matchups.edge_rows, matchups.edge_cols
        if rows.size == 0:
            return {
                "pagerank": np.array([]),
                "node_ids": [],
                "node_to_idx": {},
                "loss_weights": None,
            }

        # Edge weight under the current strengths: summed decay times S**beta.
        strength = np.array(
            [tournament_influence.get(int(t), 1.0) for t in matchups.tournament_ids],
            dtype=float,
        )
        weights = matchups.edge_weights(strength**self.config.engine.beta)

        # Denominators + normalization (legacy smoothing semantics)
        size = len(node_ids)
        loss_weights = np.bincount(rows, weights=weights, minlength=size)
        win_weights = np.bincount(cols, weights=weights, minlength=size)
        denom = self.smoothing_strategy.denom(loss_weights, win_weights)
        edge_denom = denom[rows]
        normalized = np.zeros(weights.size, dtype=np.float64)
        np.divide(weights, edge_denom, out=normalized, where=edge_denom != 0.0)

        adjacency = matchups.adjacency(normalized)

        # Row-oriented PageRank uses the existing dangling-node policy.
        pr_cfg = PageRankConfig(
            alpha=self.config.pagerank.alpha,
            tol=self.config.pagerank.tol,
            max_iter=self.config.pagerank.max_iter,
            orientation="row",
            redistribute_dangling=True,
        )
        r = pagerank_from_adjacency(adjacency, teleport, pr_cfg)

        return {
            "pagerank": r,
            "node_ids": node_ids,
            "node_to_idx": matchups.node_to_idx,
            "loss_weights": loss_weights,
            "win_weights": win_weights,
            "denom": denom,
        }

    @staticmethod
    def _denominator_frame(
        matchups: TournamentMatchups, tick_result: dict
    ) -> pl.DataFrame | None:
        """Final-tick denominators for the players who have outgoing edges."""
        loss_weights = tick_result.get("loss_weights")
        if loss_weights is None:
            return None
        losers = np.unique(matchups.edge_rows)
        denom = tick_result["denom"][losers]
        return pl.DataFrame(
            {
                "loser_user_id": np.asarray(matchups.node_ids)[losers].tolist(),
                "loss_weights": loss_weights[losers],
                "win_weights": tick_result["win_weights"][losers],
                "denom": denom,
                "lambda": denom - loss_weights[losers],
            }
        )

    # ------------------------------------------------------ legacy-compatible tock
    def _compute_tournament_influence_compat(
        self,
        scores: np.ndarray,
        participant_index: dict[int, np.ndarray],
        *,
        method: str,
        global_prior: float,
    ) -> dict[int, float]:
        """Mirror legacy _compute_tournament_influence aggregation."""
        out: dict[int, float] = {}
        for tid, index in participant_index.items():
            if index.size == 0:
                # if empty, treat as single prior to avoid NaN and keep tournament alive
                arr = np.array([global_prior], dtype=float)
            else:
                # A participant without an edge has no score and counts at the prior.
                arr = np.where(index < 0, global_prior, scores[index])

            if method == "mean" or method == "arithmetic":
                S_raw = float(arr.mean())
            elif method == "sum":
                S_raw = float(arr.sum())
            elif method == "median":
                S_raw = float(np.median(arr))
            elif method == "top_20_sum":
                S_raw = float(np.sort(arr)[-min(20, arr.size) :].sum())
            elif method == "log_top_20_sum":
                top = float(np.sort(arr)[-min(20, arr.size) :].sum())
                # normalize per-tournament later; keep raw for now
                S_raw = top
            elif method == "sqrt_top_20_sum":
                top = float(np.sort(arr)[-min(20, arr.size) :].sum())
                S_raw = math.sqrt(max(top, 0.0))
            elif method == "top_10_sum":
                S_raw = float(np.sort(arr)[-min(10, arr.size) :].sum())
            elif method == "top_20_mean":
                k = min(20, arr.size)
                S_raw = float(np.sort(arr)[-k:].mean())
            else:
                raise ValueError(f"Unknown influence_agg_method: {method}")

            out[int(tid)] = S_raw

        # Mean-normalize
        vals = np.array(list(out.values()), dtype=float)
        m = float(vals.mean()) if vals.size else 1.0
        if m == 0.0 or not np.isfinite(m):
            m = 1.0
        out = {k: (v / m) for k, v in out.items()}

        # Special handling for log_top_20_sum (legacy: log1p after normalization, then renormalize)
        if method == "log_top_20_sum":
            vals = np.array(list(out.values()), dtype=float)
            vals = np.log1p(np.maximum(vals, 0.0))
            m2 = float(vals.mean()) if vals.size else 1.0
            m2 = m2 if m2 > 0 else 1.0
            out = {k: (vals[i] / m2) for i, k in enumerate(out.keys())}

        return out
