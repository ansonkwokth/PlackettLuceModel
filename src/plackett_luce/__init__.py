"""Standalone PyTorch Plackett-Luce listwise ranking and top-k probability package."""

from plackett_luce.backbones import LinearScorer, MLPScorer, SetContextScorer
from plackett_luce.calibration import TemperatureScaler
from plackett_luce.data import (
    RankedBatch,
    from_dataframe,
    pad_ranking_groups,
    ranks_to_permutation,
)
from plackett_luce.datasets import generate_synthetic_rankings
from plackett_luce.functional import (
    marginal_rank_probs,
    normalize_item_mask,
    ordered_subset_prob,
    plackett_luce_nll,
    sample_rankings,
    subset_in_top_k_prob,
    unordered_subset_prob,
    win_probs,
)
from plackett_luce.model import PlackettLuceModel, TrainingHistory
from plackett_luce.utils import EarlyStopper

__version__ = "0.2.0"

__all__ = [
    "EarlyStopper",
    "LinearScorer",
    "MLPScorer",
    "PlackettLuceModel",
    "RankedBatch",
    "SetContextScorer",
    "TemperatureScaler",
    "TrainingHistory",
    "__version__",
    "from_dataframe",
    "generate_synthetic_rankings",
    "marginal_rank_probs",
    "normalize_item_mask",
    "ordered_subset_prob",
    "pad_ranking_groups",
    "plackett_luce_nll",
    "ranks_to_permutation",
    "sample_rankings",
    "subset_in_top_k_prob",
    "unordered_subset_prob",
    "win_probs",
]
