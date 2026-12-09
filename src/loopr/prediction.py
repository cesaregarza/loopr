"""Team-strength inputs for a one-parameter Bradley–Terry forecast."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

# The original SendouQ BT transform floors each positive team strength at 1e-12.
_LOG_STRENGTH_FLOOR = math.log(1e-12)


def bt_matchup_margin(
    log_scores: Mapping[int, float],
    side_a: Iterable[int],
    side_b: Iterable[int],
) -> float:
    """Return log strength(A) minus log strength(B) for two expected lineups.

    A player's contribution is exp(log_score). A player missing from log_scores
    contributes one unit, the value of a neutral log score. Supply one ID per
    roster slot and use log scores from either LOOPR ranking method. Both rosters
    must be nonempty. For a slope fitted on earlier forecasts, P(A wins) is
    expit(slope * margin).
    """

    def log_strength_parts(roster: Iterable[int]) -> tuple[float, float]:
        scores = [float(log_scores.get(player, 0.0)) for player in roster]
        if not scores:
            raise ValueError("Both lineups must contain at least one player.")
        if not all(math.isfinite(score) for score in scores):
            raise ValueError("Player log scores must be finite.")
        peak = max(scores)
        remainder = math.log(math.fsum(math.exp(score - peak) for score in scores))
        if peak + remainder < _LOG_STRENGTH_FLOOR:
            return _LOG_STRENGTH_FLOOR, 0.0
        return peak, remainder

    # Subtract the common scale before adding the smaller log-sum terms.
    # Even when both sides have a very large peak, roster-size differences survive.
    peak_a, rest_a = log_strength_parts(side_a)
    peak_b, rest_b = log_strength_parts(side_b)
    return (peak_a - peak_b) + (rest_a - rest_b)
