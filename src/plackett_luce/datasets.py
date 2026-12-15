"""Synthetic listwise ranking dataset generators for benchmarks and examples."""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from plackett_luce.data import RankedBatch, pad_ranking_groups
from plackett_luce.functional import sample_rankings


def synthetic_utility(features: Tensor) -> Tensor:
    """Deterministic nonlinear ground-truth utility function for synthetic items."""
    n_features = features.shape[-1]
    weights = torch.linspace(
        0.8, -0.6, steps=n_features, dtype=features.dtype, device=features.device
    )
    linear_part = features @ weights
    nonlinear_part = 0.35 * torch.sin(features[..., 0])
    if n_features >= 3:
        nonlinear_part = nonlinear_part + 0.25 * (features[..., 1] * features[..., 2])
    return linear_part + nonlinear_part


def generate_synthetic_rankings(
    num_samples: int = 500,
    num_items: int | tuple[int, int] = 10,
    num_features: int = 8,
    seed: int = 42,
    sample_from_plackett_luce: bool = True,
) -> RankedBatch:
    """Generate synthetic fixed- or variable-length Plackett-Luce ranking data.

    Unlike setting global RNG state on import, randomness is isolated to a local
    generator controlled by ``seed``.

    Args:
        num_samples: Number of ranking lists to generate.
        num_items: Fixed integer item count or ``(min_items, max_items)`` inclusive range.
        num_features: Number of features per candidate item.
        seed: Random seed for reproducible synthetic generation.
        sample_from_plackett_luce: If ``True``, draw rankings from the true
            Plackett-Luce distribution ``P(pi | s)``; if ``False``, sort deterministically
            by ground-truth utility.

    Returns:
        ``RankedBatch`` containing ``features``, ``rankings``, and ``item_mask``.
    """
    if num_samples <= 0:
        raise ValueError("num_samples must be positive")
    if num_features <= 0:
        raise ValueError("num_features must be positive")

    if isinstance(num_items, int):
        if num_items < 2:
            raise ValueError("num_items must be >= 2")
        min_items, max_items = num_items, num_items
    else:
        min_items, max_items = num_items
        if min_items < 2 or min_items > max_items:
            raise ValueError(f"Expected 2 <= min_items <= max_items, got {(min_items, max_items)}")

    np_rng = np.random.default_rng(seed)
    torch_gen = torch.Generator(device="cpu")
    torch_gen.manual_seed(seed)

    features_list: list[Tensor] = []
    rankings_list: list[Tensor] = []

    for _ in range(num_samples):
        n_i = int(np_rng.integers(min_items, max_items + 1))
        x_i = torch.randn((n_i, num_features), generator=torch_gen, dtype=torch.float32)
        utilities = synthetic_utility(x_i)
        if sample_from_plackett_luce:
            ranking = sample_rankings(utilities, n_samples=1, generator=torch_gen).squeeze(0)
        else:
            ranking = torch.argsort(utilities, descending=True)
        features_list.append(x_i)
        rankings_list.append(ranking)

    return pad_ranking_groups(
        features_list=features_list,
        rankings_list=rankings_list,
        group_ids=list(range(num_samples)),
    )
