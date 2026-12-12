from __future__ import annotations

import time
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
import scipy.sparse as sp

from loopr._snapshot import timestamp
from loopr.algorithms._log_odds_common import (
    last_activity_from_metrics,
    reporting_exposure,
    resolve_lambda,
    teleport_from_share,
)
from loopr.algorithms._lineup import rank_resolved_lineups
from loopr.algorithms._teammates import teammate_log_scores
from loopr.core import (
    Clock,
    ExposureLogOddsConfig,
    ExposureLogOddsResult,
    PageRankConfig,
    apply_inactivity_decay,
    build_exposure_triplets,
    pagerank_from_adjacency,
)
from loopr.core.connectivity import (
    analyze_match_connectivity,
    filter_resolved_matches_to_entities,
)
from loopr.core.logging import get_logger
from loopr.core.preparation import (
    group_team_members,
    prepare_graph_inputs,
    prepare_weighted_matches,
    resolve_match_participants,
)
from loopr.core.results import LineupPairSupport, RankResult
from loopr.schema import prepare_rank_inputs

if TYPE_CHECKING:
    from loopr.algorithms._lineup_support import LineupSupportDesign
    from loopr.analysis.loo_analyzer import LOOAnalyzer


COMPONENT_POLICY_KEEP_LARGEST = "keep_largest"
COMPONENT_POLICY_ALLOW = "allow"
COMPONENT_POLICY_ERROR = "error"
VALID_COMPONENT_POLICIES = {
    COMPONENT_POLICY_KEEP_LARGEST,
    COMPONENT_POLICY_ALLOW,
    COMPONENT_POLICY_ERROR,
}


class ExposureLogOddsEngine:
    """Exposure Log-Odds rating engine using modular components.

    Semantics:
      - Teleport ρ is exposure-based (sum of match pair 'share' per entity)
      - Two PageRanks with the SAME ρ (col-stochastic)
      - Lambda auto-tuned to ~2.5% of median PR per node (dividing by median ρ)
      - Reporting 'exposure' uses the summed match-pair weight
      - Optional time-decay after inactivity delay
      - Public output schema uses neutral entity identifiers
    """

    def __init__(
        self,
        config: ExposureLogOddsConfig | None = None,
        *,
        now_ts: float | None = None,
        clock: Clock | None = None,
        as_of: float | str | None = None,
    ) -> None:
        if as_of is not None and (clock is not None or now_ts is not None):
            raise ValueError("as_of sets the decay clock. Omit now_ts and clock.")
        self._as_of = None if as_of is None else timestamp(as_of)
        if self._as_of is not None:
            now_ts = self._as_of
        self._board: pl.DataFrame | None = None
        self.config = config or ExposureLogOddsConfig()
        self.logger = get_logger(self.__class__.__name__)

        if clock is not None:
            self.clock = clock
        else:
            self.clock = Clock(
                now_timestamp=(now_ts if now_ts is not None else time.time())
            )

        self.last_result: RankResult | None = None
        self._last_rho: np.ndarray | None = None
        self._lineup_support: LineupSupportDesign | None = None
        self._loo_analyzer: LOOAnalyzer | None = None
        self._loo_matches_df: pl.DataFrame | None = None
        self._loo_players_df: pl.DataFrame | None = None
        self._converted_matches_df: pl.DataFrame | None = None
        self.last_stage_timings: dict[str, float] | None = None
        self.last_connectivity_report: dict[str, Any] | None = None

    def _replace_loo_inputs(
        self, matches: pl.DataFrame | None = None, rho: np.ndarray | None = None,
    ) -> None:
        """Invalidate diagnostics when a new ranking (including an empty one) is ready."""
        self._converted_matches_df = matches
        self._lineup_support = None
        self._last_rho = rho
        self._loo_analyzer = None
        self._loo_matches_df = None
        self._loo_players_df = None

    def _connectivity_message(
        self,
        report: Any,
        *,
        component_policy: str,
        kept_match_count: int,
        total_match_count: int,
    ) -> str:
        largest_share = report.largest_component_share_fraction or 0.0
        dropped_match_count = max(0, total_match_count - kept_match_count)
        base = (
            "Resolved comparison graph has "
            f"{report.component_count} disconnected components. "
            f"Largest component retains {largest_share:.1%} of share mass."
        )
        if component_policy == COMPONENT_POLICY_KEEP_LARGEST:
            return (
                f"{base} Keeping only the largest component dropped "
                f"{dropped_match_count} resolved matches and "
                f"{report.total_entity_count - report.largest_component_entity_count} entities."
            )
        if component_policy == COMPONENT_POLICY_ALLOW:
            return (
                f"{base} Proceeding with all components means cross-component "
                "ordering is not data-supported."
            )
        return (
            f"{base} Ranking with component_policy='error' is disabled until "
            "the data is filtered or repaired."
        )

    def _rank_internal(
        self,
        matches: pl.DataFrame,
        participants: pl.DataFrame,
        tournament_influence: dict[int, float] | None = None,
        *,
        appearances: pl.DataFrame | None = None,
        component_policy: str = COMPONENT_POLICY_KEEP_LARGEST,
        include_teammate_score: bool = False,
        method: str = "pagerank",
    ) -> pl.DataFrame:
        """Rank prepared inputs using the requested player scoring method.

        Args:
            matches: DataFrame containing match data.
            participants: DataFrame containing prepared participant data.
            tournament_influence: Optional mapping of tournament IDs to influence weights.

        Returns:
            DataFrame containing entity rankings.
        """
        if method not in ("pagerank", "lineup"):
            raise ValueError("method must be 'pagerank' or 'lineup'")
        if method == "lineup" and include_teammate_score:
            raise ValueError("include_teammate_score is defined for method='pagerank'.")
        if component_policy not in VALID_COMPONENT_POLICIES:
            raise ValueError(
                "component_policy must be one of: "
                + ", ".join(sorted(VALID_COMPONENT_POLICIES))
            )

        start_time = time.perf_counter()
        stage_timings: dict[str, float] = {}
        participants_df = participants
        stage_timings["input_normalization"] = 0.0
        self.last_connectivity_report = None

        # 1) Get active entities and tournament influences via tick-tock.
        #    Union them with entities who actually appear in matches so subs are kept.
        stage_start = time.perf_counter()
        if self.config.use_tick_tock_active:
            self.logger.info(
                "Running tick-tock to obtain active entities & tournament influences..."
            )
            tick = self._run_tick_tock_for_active_entities(
                matches, participants_df
            )
            active_entities = tick["active_entities"]
            tournament_influence = tick["tournament_influence"]
        else:
            self.logger.info("Skipping tick-tock (use_tick_tock_active=False)")
            active_entities = participants_df["user_id"].to_list()
            tournament_influence = tournament_influence or {}
        stage_timings["active_resolution"] = time.perf_counter() - stage_start

        # 2) Convert matches into compact per-match lists with roster expansion and weights
        self.logger.info("Converting matches...")
        stage_start = time.perf_counter()
        roster_source = group_team_members(participants_df)
        weighted_matches = prepare_weighted_matches(
            matches,
            tournament_influence or {},
            self.clock.now,
            self.config.decay.decay_rate,
            self.config.engine.beta,
        )
        resolved = resolve_match_participants(
            weighted_matches,
            participants_df,
            rosters=roster_source,
            appearances=appearances,
            include_share=True,
        )
        if resolved.matches.is_empty():
            self.logger.warning(
                "No valid matches after conversion; returning empty result."
            )
            stage_timings["match_preparation"] = time.perf_counter() - stage_start
            stage_timings["total"] = time.perf_counter() - start_time
            self.last_stage_timings = stage_timings
            self.last_connectivity_report = {
                "component_policy": component_policy,
                "component_count": 0,
                "largest_component_share_fraction": None,
                "largest_component_weight_fraction": None,
                "largest_component_node_fraction": None,
                "disconnected_share_fraction": None,
                "warning_message": None,
                "kept_match_count": 0,
                "dropped_match_count": 0,
                "kept_entity_count": 0,
                "dropped_entity_count": 0,
            }
            self.last_result = None
            self._replace_loo_inputs()
            return pl.DataFrame()

        connectivity_report = analyze_match_connectivity(resolved.matches)
        resolved_matches = resolved.matches
        filtered_active_entities = active_entities
        warning_message: str | None = None
        if connectivity_report.is_disconnected:
            if component_policy == COMPONENT_POLICY_ERROR:
                raise ValueError(
                    self._connectivity_message(
                        connectivity_report,
                        component_policy=component_policy,
                        kept_match_count=resolved.matches.height,
                        total_match_count=resolved.matches.height,
                    )
                )
            if component_policy == COMPONENT_POLICY_KEEP_LARGEST:
                resolved_matches = filter_resolved_matches_to_entities(
                    resolved_matches,
                    connectivity_report.largest_component_entity_ids,
                )
                kept_ids = set(connectivity_report.largest_component_entity_ids)
                filtered_active_entities = [
                    entity_id
                    for entity_id in active_entities
                    if entity_id in kept_ids
                ]

            warning_message = self._connectivity_message(
                connectivity_report,
                component_policy=component_policy,
                kept_match_count=resolved_matches.height,
                total_match_count=resolved.matches.height,
            )
            self.logger.warning(warning_message)

        mdf = resolved_matches
        kept_entity_count = (
            connectivity_report.largest_component_entity_count
            if connectivity_report.is_disconnected
            and component_policy == COMPONENT_POLICY_KEEP_LARGEST
            else connectivity_report.total_entity_count
        )
        dropped_entity_count = (
            connectivity_report.total_entity_count - kept_entity_count
        )
        self.last_connectivity_report = {
            "component_policy": component_policy,
            "component_count": connectivity_report.component_count,
            "largest_component_share_fraction": (
                connectivity_report.largest_component_share_fraction
            ),
            "largest_component_weight_fraction": (
                connectivity_report.largest_component_weight_fraction
            ),
            "largest_component_node_fraction": (
                connectivity_report.largest_component_node_fraction
            ),
            "disconnected_share_fraction": (
                connectivity_report.disconnected_share_fraction
            ),
            "warning_message": warning_message,
            "kept_match_count": mdf.height,
            "dropped_match_count": max(0, resolved.matches.height - mdf.height),
            "kept_entity_count": kept_entity_count,
            "dropped_entity_count": dropped_entity_count,
        }
        if method == "lineup":
            stage_timings["match_preparation"] = time.perf_counter() - stage_start
            lineup_start = time.perf_counter()
            result, state = rank_resolved_lineups(
                mdf, filtered_active_entities, self.config, self.clock.now
            )
            stage_timings["lineup_fit"] = time.perf_counter() - lineup_start
            stage_timings["total"] = time.perf_counter() - start_time
            state.stage_timings = stage_timings.copy()
            state.computation_time = stage_timings["total"]
            self.last_result = state
            self.last_stage_timings = stage_timings
            self.tournament_influence = tournament_influence
            self._replace_loo_inputs(mdf)
            return result

        graph_inputs = prepare_graph_inputs(mdf, active_entities=filtered_active_entities)
        stage_timings["match_preparation"] = time.perf_counter() - stage_start
        entity_metrics = graph_inputs.entity_metrics

        # 3) Use the shared graph-prep artifacts for node setup.
        stage_start = time.perf_counter()
        node_ids = graph_inputs.node_ids
        if not node_ids:
            self.logger.warning(
                "No active or appeared entities after union; returning empty result."
            )
            stage_timings["node_setup"] = time.perf_counter() - stage_start
            stage_timings["total"] = time.perf_counter() - start_time
            self.last_stage_timings = stage_timings
            self.last_result = None
            self._replace_loo_inputs()
            return pl.DataFrame()
        node_to_idx = graph_inputs.node_to_idx
        num_nodes = len(node_ids)
        index_mapping = graph_inputs.index_mapping

        # 4) Build teleport ρ from exposure mass
        rho = teleport_from_share(
            mdf,
            node_to_idx,
            aggregated_metrics=entity_metrics,
            index_mapping=index_mapping,
        )
        stage_timings["node_setup"] = time.perf_counter() - stage_start

        # 5) Triplets for A_win (loser -> winner), then mirror for A_loss
        stage_start = time.perf_counter()
        rows, cols, data = build_exposure_triplets(graph_inputs)
        adjacency_win = sp.csr_matrix(
            (data, (rows, cols)), shape=(num_nodes, num_nodes)
        )
        stage_timings["graph_build"] = time.perf_counter() - stage_start

        pr_cfg = PageRankConfig(
            alpha=self.config.pagerank.alpha,
            tol=self.config.pagerank.tol,
            max_iter=self.config.pagerank.max_iter,
            orientation="col",
            redistribute_dangling=True,
        )

        # 6) Win & loss PageRanks with SAME ρ
        stage_start = time.perf_counter()
        self.logger.info("Computing win PageRank...")
        win_pagerank = pagerank_from_adjacency(adjacency_win, rho, pr_cfg)
        self.logger.info("Computing loss PageRank...")
        loss_pagerank = pagerank_from_adjacency(
            adjacency_win.transpose().tocsr(),
            rho,
            pr_cfg,
        )
        stage_timings["pagerank"] = time.perf_counter() - stage_start

        # 7) Lambda smoothing
        stage_start = time.perf_counter()
        lambda_smooth = resolve_lambda(
            win_pagerank,
            rho,
            lambda_mode=self.config.lambda_mode,
            fixed_lambda=self.config.fixed_lambda,
            fallback=self.config.engine.lambda_smooth or 1e-4,
        )
        self.logger.info(f"Lambda used: {lambda_smooth:.6f}")

        # 8) Log-odds scores
        win_smooth = win_pagerank + lambda_smooth * rho
        loss_smooth = loss_pagerank + lambda_smooth * rho
        odds = win_smooth / loss_smooth
        scores = np.log(odds) if self.config.apply_log_transform else odds
        # The optional output is in log units even if the caller requests ratios.
        extra_log_scores = (
            np.log(odds)
            if include_teammate_score and not self.config.apply_log_transform
            else None
        )

        # 9) Inactivity decay
        if self.config.engine.score_decay_rate > 0:
            last_ts = self._last_activity_times(
                entity_metrics,
                index_mapping,
                num_nodes,
            )
            decay_args = (
                last_ts,
                self.clock.now,
                self.config.engine.score_decay_delay_days,
                self.config.engine.score_decay_rate,
            )
            scores = apply_inactivity_decay(scores, *decay_args)
            if extra_log_scores is not None:
                extra_log_scores = apply_inactivity_decay(extra_log_scores, *decay_args)

        # 10) Calculate reporting exposure
        exposure = reporting_exposure(
            mdf,
            node_to_idx,
            aggregated_metrics=entity_metrics,
            index_mapping=index_mapping,
        )
        stage_timings["score_postprocess"] = time.perf_counter() - stage_start

        # 11) Apply minimum exposure filter if configured
        mask = np.ones(num_nodes, dtype=bool)
        if self.config.engine.min_exposure is not None:
            mask = exposure >= float(self.config.engine.min_exposure)

        extra_columns = {}
        if include_teammate_score:
            adjustment_start = time.perf_counter()
            extra_columns["teammate_log_score"] = teammate_log_scores(
                mdf, node_ids, scores if extra_log_scores is None else extra_log_scores
            )
            stage_timings["teammate_adjustment"] = time.perf_counter() - adjustment_start

        # 12) Build result dataframe
        stage_start = time.perf_counter()
        result = (
            pl.DataFrame(
                {
                    "id": node_ids,
                    "score": scores,
                    "win_pr": win_pagerank,
                    "loss_pr": loss_pagerank,
                    "exposure": exposure,
                    **extra_columns,
                }
            )
            .filter(pl.Series("active", mask))
            .sort(["score", "id"], descending=[True, False])
            .with_row_index("player_rank", offset=1)
            .with_columns(pl.col("player_rank").cast(pl.Int64))
        )
        stage_timings["result_assembly"] = time.perf_counter() - stage_start

        # 13) Store diagnostics for downstream analysis
        elapsed = time.perf_counter() - start_time
        stage_timings["total"] = elapsed
        self.last_stage_timings = stage_timings
        self.last_result = ExposureLogOddsResult(
            scores=scores,
            ids=node_ids,
            win_pagerank=win_pagerank,
            loss_pagerank=loss_pagerank,
            teleport=rho,
            exposure=exposure,
            lambda_used=lambda_smooth,
            active_mask=mask,
            raw_scores=scores.copy(),
            computation_time=elapsed,
            stage_timings=stage_timings.copy(),
        )

        self._replace_loo_inputs(mdf, rho)

        # Store tournament influence for analysis tools
        self.tournament_influence = tournament_influence

        self.logger.info(
            "Exposure Log-Odds ranking completed in %.2fs", elapsed
        )
        return result

    def rank_entities(
        self,
        matches: pl.DataFrame,
        participants: pl.DataFrame,
        tournament_influence: dict[int, float] | None = None,
        *,
        appearances: pl.DataFrame | None = None,
        component_policy: str = COMPONENT_POLICY_KEEP_LARGEST,
        include_teammate_score: bool = False,
        method: str = "pagerank",
        tie_method: str = "min",
    ) -> pl.DataFrame:
        """Rank entities. Equal scores share a rank unless tie_method is ordinal."""
        self._board = None
        self._replace_loo_inputs()
        self.last_result = None
        self.last_connectivity_report = None
        self.last_stage_timings = None
        if tie_method not in ("min", "ordinal"):
            raise ValueError("tie_method must be 'min' or 'ordinal'.")
        inputs = prepare_rank_inputs(
            matches, participants, appearances, as_of=self._as_of
        )
        result = self._rank_internal(
            inputs.matches,
            inputs.participants,
            tournament_influence,
            appearances=inputs.appearances,
            component_policy=component_policy,
            include_teammate_score=include_teammate_score,
            method=method,
        )
        if result.is_empty():
            if method == "lineup":
                return pl.DataFrame(
                    schema={
                        "player_rank": pl.Int64,
                        "entity_id": pl.Int64,
                        "score": pl.Float64,
                        "exposure": pl.Float64,
                    }
                )
            if include_teammate_score:
                return result.with_columns(
                    pl.Series("teammate_log_score", [], dtype=pl.Float64)
                )
            return result
        if tie_method == "min":
            result = result.with_columns(
                pl.col("score")
                .rank("min", descending=True)
                .cast(pl.Int64)
                .alias("player_rank")
            )
        self._board = result.rename({"id": "entity_id"})
        return self._board.clone()

    def _player_row(self, entity_id: int) -> dict[str, Any]:
        if self._board is None:
            raise ValueError("Call rank_entities() on a nonempty history first.")
        row = self._board.filter(pl.col("entity_id") == entity_id)
        if row.is_empty():
            raise ValueError(f"Player {entity_id} is absent from the leaderboard.")
        return row.row(0, named=True)

    def explain_player(self, entity_id: int, *, impacts: int = 0) -> dict[str, Any]:
        """Return the player's score components and record in the last fitted schedule.

        A positive impacts limit also runs PageRank leave-one-match-out analysis.
        The default summary does not prepare solvers or rerank the league.
        """
        row = self._player_row(entity_id)
        if type(impacts) is not int or impacts < 0:
            raise ValueError("impacts must be a nonnegative integer.")
        matches = self._converted_matches_df
        assert matches is not None
        wins = pl.col("winners").list.contains(entity_id)
        losses = pl.col("losers").list.contains(entity_id)
        played = matches.filter(wins | losses)
        record = played.select(
            pl.len().alias("matches"),
            wins.sum().alias("wins"),
            losses.sum().alias("losses"),
            pl.col("tournament_id").n_unique().alias("events"),
            pl.col("ts").max().alias("last_played"),
        )
        row.update(record.row(0, named=True))
        if impacts:
            row["impacts"] = self.analyze_entity_matches(entity_id, limit=impacts)
        return row

    def compare_players(self, entity_a: int, entity_b: int) -> dict[str, Any]:
        """Return two ranking rows, signed score gap and lineup evidence.

        Omit the gap when no positive-weight path or no games distinguish them.
        """
        a, b = self._player_row(entity_a), self._player_row(entity_b)
        support = self.lineup_pair_support(entity_a, entity_b)
        comparable = support.same_component and support.distinguishing_games > 0
        return {
            "a": a,
            "b": b,
            "score_gap": a["score"] - b["score"] if comparable else None,
            "support": support,
        }

    def lineup_pair_support(self, entity_a: int, entity_b: int) -> LineupPairSupport:
        """Measure evidence for a pair's lineup coefficient difference in the last fit.

        Uses the resolved games, weights and component policy of either ranking method.
        The fraction measures remaining unit-prior variance before inactivity decay.
        Separate positive-weight components have no estimate of their relative level.
        """
        if self.last_result is None or self._converted_matches_df is None:
            raise ValueError("Call rank_entities() on a nonempty history first.")
        if entity_a == entity_b:
            raise ValueError("Choose two distinct entity IDs.")
        if self._lineup_support is None:
            from loopr.algorithms._lineup_support import LineupSupportDesign

            self._lineup_support = LineupSupportDesign(
                self._converted_matches_df, self.last_result.ids
            )
        return self._lineup_support.compare(entity_a, entity_b)

    def prepare_loo_analyzer(
        self,
        matches_df: pl.DataFrame | None = None,
        players_df: pl.DataFrame | None = None,
        force_rebuild: bool = False,
        *, defer_solvers: bool = False,
    ) -> None:
        """
        Prepare LOO analyzer with pre-factorized solvers for fast repeated analysis.

        This should be called after rank_entities() to set up the LOO infrastructure.
        The analyzer is cached and reused unless force_rebuild is True.

        Args:
            matches_df: Optional matches DataFrame (uses internal converted if None)
            players_df: Optional players DataFrame (uses last ranking data if None)
            force_rebuild: Force rebuild even if analyzer exists
            defer_solvers: Prepare each exact factorization on first use.
        """
        if self.last_result is None:
            raise ValueError(
                "Must call rank_entities() before preparing LOO analyzer"
            )

        if not isinstance(self.last_result, ExposureLogOddsResult):
            raise ValueError("Match-impact diagnostics require a PageRank fit.")

        # Use internal converted matches if not provided
        if matches_df is None:
            if self._converted_matches_df is None:
                raise ValueError(
                    "No converted matches available. Call rank_entities() first."
                )
            matches_df = self._converted_matches_df
            self.logger.info("Using internally converted matches dataframe")

        # Use last result's entity data if not provided
        if players_df is None:
            players_df = pl.DataFrame(
                {
                    "entity_id": self.last_result.ids,
                    "name": [f"Entity_{entity_id}" for entity_id in self.last_result.ids],
                }
            )
            self.logger.info("Using entity IDs from last ranking result")

        # Check if we need to rebuild
        if not force_rebuild and self._loo_analyzer is not None:
            # Check if data has changed
            if (
                self._loo_matches_df is not None
                and matches_df.equals(self._loo_matches_df)
                and self._loo_players_df is not None
                and players_df.equals(self._loo_players_df)
            ):
                if not defer_solvers:
                    self._loo_analyzer.prepare_solvers()
                self.logger.info(
                    "LOO analyzer already prepared, reusing existing infrastructure"
                )
                return

        self.logger.info("Preparing LOO analyzer...")
        from loopr.analysis.loo_analyzer import LOOAnalyzer

        start_time = time.time()
        self._loo_analyzer = LOOAnalyzer(
            self, matches_df, players_df, defer_solvers=defer_solvers
        )
        self._loo_matches_df = matches_df
        self._loo_players_df = players_df

        prep_time = time.time() - start_time
        self.logger.info(f"LOO analyzer prepared in {prep_time:.2f}s")
        self.logger.info(f"  - {len(self._loo_analyzer.node_to_idx)} nodes")
        self.logger.info(f"  - {self._loo_analyzer.A_win.nnz} win edges")
        self.logger.info(f"  - {self._loo_analyzer.A_loss.nnz} loss edges")
        self.logger.info(
            f"  - {matches_df.height} matches cached"
        )

    def analyze_match_impact(
        self,
        match_id: int,
        entity_id: int,
        include_teleport: bool = True,
        *,
        event_id: int | None = None,
        score_tolerance: float | None = None,
    ) -> dict[str, Any]:
        """
        Analyze the impact of removing a match on an entity's score.

        Automatically prepares LOO analyzer if needed.
        Uses pre-factorized solvers for extremely fast analysis.

        Args:
            event_id: Disambiguates a match ID reused across events
            match_id: Match to analyze
            entity_id: Entity to check impact for
            include_teleport: Whether to include teleport vector changes
            score_tolerance: Optional absolute log-score error target. Supplying a
                positive tolerance requests adaptive iteration with an exact fallback.

        Returns:
            Dictionary with impact analysis
        """
        # Auto-prepare LOO analyzer if not ready
        if self._loo_analyzer is None:
            self.logger.info("LOO analyzer not prepared, initializing now...")
            self.prepare_loo_analyzer(defer_solvers=score_tolerance is not None)

        if score_tolerance is not None:
            return self._loo_analyzer.impact_of_match_on_entity_variant(
                match_id, entity_id, include_teleport=include_teleport,
                variant="adaptive", event_id=event_id, score_tolerance=score_tolerance,
            )
        return self._loo_analyzer.impact_of_match_on_entity(
            match_id, entity_id, include_teleport, event_id=event_id
        )

    def analyze_match_impacts(
        self, match_id: int, entity_ids: Iterable[int], include_teleport: bool = True,
        *, event_id: int | None = None, perturbation_steps: int | None = None,
    ) -> list[dict[str, Any]]:
        """Compute effects of removing one match for several players at once.

        By default reports match successive exact analyze_match_impact calls in
        input order. A positive perturbation_steps uses that many terms of the
        Neumann approximation for shortlisting. Any fitted player can be requested.
        """
        if self._loo_analyzer is None:
            self.prepare_loo_analyzer(defer_solvers=True)
        return self._loo_analyzer.impacts_of_match_on_entities(
            match_id, entity_ids, include_teleport, event_id=event_id,
            perturbation_steps=perturbation_steps,
        )

    def analyze_entity_matches(
        self,
        entity_id: int,
        limit: int | None = None,
        include_teleport: bool = True,
        parallel: bool = True,
        max_workers: int = 4,
    ) -> pl.DataFrame:
        """
        Analyze impact of all matches involving an entity.

        Automatically prepares LOO analyzer if needed.
        Uses pre-factorized solvers and parallel processing for speed.

        Args:
            entity_id: Entity to analyze
            limit: Maximum number of matches to analyze
            include_teleport: Whether to include teleport changes
            parallel: Use parallel processing
            max_workers: Number of parallel workers

        Returns:
            DataFrame with match impacts sorted by score change
        """
        # Auto-prepare LOO analyzer if not ready
        if self._loo_analyzer is None:
            self.logger.info("LOO analyzer not prepared, initializing now...")
            self.prepare_loo_analyzer()

        return self._loo_analyzer.analyze_entity_matches(
            entity_id,
            limit,
            include_teleport,
            use_flux_ranking=True,
            parallel=parallel,
            max_workers=max_workers,
        )

    def get_loo_analyzer(self):
        """
        Get the underlying LOO analyzer for advanced usage.

        Returns:
            LOOAnalyzer instance or None if not prepared
        """
        return self._loo_analyzer

    # ---------------------------------------------------------------------
    # internals
    # ---------------------------------------------------------------------
    def _run_tick_tock_for_active_entities(
        self,
        matches: pl.DataFrame,
        participants: pl.DataFrame,
    ) -> dict[str, Any]:
        from loopr.algorithms.tick_tock import TickTockEngine

        engine = TickTockEngine(self.config.tick_tock)
        # Pass deterministic time if we were given one
        engine.clock = self.clock

        tt_df = engine._rank_internal(matches, participants)
        active_entities = tt_df["player_id"].to_list()
        tournament_influence_data = (
            getattr(engine, "tournament_influence", {}) or {}
        )
        return {
            "active_entities": active_entities,
            "tournament_influence": tournament_influence_data,
        }

    def _last_activity_times(
        self,
        entity_metrics: pl.DataFrame,
        index_mapping: pl.DataFrame,
        num_nodes: int,
    ) -> np.ndarray:
        """Get the last activity timestamp for each player.

        Args:
            entity_metrics: Aggregated per-entity metrics.
            index_mapping: Materialized ID->index lookup.
            num_nodes: Total number of nodes.

        Returns:
            Array of last activity timestamps.
        """
        return last_activity_from_metrics(
            entity_metrics,
            index_mapping,
            num_nodes,
            self.clock.now,
        )
