"""Standalone domain-agnostic LOOPR ranking library."""

from loopr._version import __version__
from loopr.api import rank_entities
from loopr.algorithms import LOOPREngine
from loopr.core import ExposureLogOddsConfig
from loopr.core.results import LineupPairSupport
from loopr.fit import assess_dataset_fit
from loopr.players import rank_players
from loopr.prediction import bt_matchup_margin
from loopr.schema import prepare_rank_inputs

__all__ = [
    "ExposureLogOddsConfig",
    "LOOPREngine",
    "LineupPairSupport",
    "assess_dataset_fit",
    "bt_matchup_margin",
    "prepare_rank_inputs",
    "rank_entities",
    "rank_players",
]
