"""Stateless, vectorized Plackett-Luce loss and ranking probability functions."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from typing import Literal

import torch
from torch import Tensor


def normalize_item_mask(scores: Tensor, item_mask: Tensor | None) -> Tensor:
    """Validate and convert ``item_mask`` into a boolean tensor matching ``scores``."""
    if scores.ndim != 2:
        raise ValueError(
            f"Expected 2D scores of shape (batch, max_items), got {tuple(scores.shape)}"
        )
    if item_mask is None:
        return torch.ones_like(scores, dtype=torch.bool)
    if item_mask.shape != scores.shape:
        raise ValueError(
            f"item_mask shape {tuple(item_mask.shape)} "
            f"must match scores shape {tuple(scores.shape)}"
        )
    return item_mask.to(device=scores.device, dtype=torch.bool)


def _prepare_scores_2d(
    scores: Tensor,
    item_mask: Tensor | None,
) -> tuple[Tensor, Tensor, bool]:
    """Accept either 1D ``(max_items,)`` or 2D ``(batch, max_items)`` scores."""
    squeeze_batch = False
    if scores.ndim == 1:
        scores_2d = scores.unsqueeze(0)
        mask_in = (
            item_mask.unsqueeze(0) if item_mask is not None and item_mask.ndim == 1 else item_mask
        )
        squeeze_batch = True
    elif scores.ndim == 2:
        scores_2d = scores
        mask_in = item_mask
    else:
        raise ValueError(f"Expected 1D or 2D scores tensor, got shape {tuple(scores.shape)}")
    mask_2d = normalize_item_mask(scores_2d, mask_in)
    return scores_2d, mask_2d, squeeze_batch


def plackett_luce_nll(
    scores: Tensor,
    rankings: Tensor,
    item_mask: Tensor | None = None,
    top_k: int | None = None,
    position_weights: Tensor | Sequence[float] | None = None,
    reduction: Literal["mean", "sum", "none"] = "mean",
) -> Tensor:
    """Compute the masked Plackett-Luce negative log-likelihood.

    Args:
        scores: Float tensor of item logits with shape ``(batch_size, max_items)``.
        rankings: Integer tensor of 0-based item indices ordered from 1st place onward
            with shape ``(batch_size, max_ranked)``. Entries ``< 0`` (typically ``-1``)
            denote padded or unranked positions; unchosen valid items still remain in
            earlier choice-set denominators.
        item_mask: Optional boolean/binary mask of shape ``(batch_size, max_items)``
            marking valid items in each sample's candidate pool.
        top_k: Optional positive integer truncating the likelihood to the top ``k``
            ranking stages.
        position_weights: Optional non-negative weights per ranking stage (length at
            least the effective number of stages).
        reduction: Reduction across the batch: ``"mean"``, ``"sum"``, or ``"none"``.

    Returns:
        Scalar loss tensor (for ``"mean"`` or ``"sum"``) or 1D tensor of shape
        ``(batch_size,)`` (for ``"none"``).
    """
    if scores.ndim != 2:
        raise ValueError(
            f"Expected 2D scores of shape (batch, max_items), got {tuple(scores.shape)}"
        )
    if rankings.ndim != 2 or rankings.shape[0] != scores.shape[0]:
        raise ValueError(
            f"Expected 2D rankings with batch size {scores.shape[0]}, got {tuple(rankings.shape)}"
        )
    if top_k is not None and top_k <= 0:
        raise ValueError(f"top_k must be a positive integer, got {top_k}")
    if reduction not in ("mean", "sum", "none"):
        raise ValueError(f"Unsupported reduction: {reduction!r}")

    batch_size, max_items = scores.shape
    mask = normalize_item_mask(scores, item_mask)
    rankings_long = rankings.to(device=scores.device, dtype=torch.long)

    max_stages = rankings_long.shape[1]
    effective_stages = min(max_stages, top_k) if top_k is not None else max_stages

    if position_weights is None:
        stage_weights = torch.ones(effective_stages, dtype=scores.dtype, device=scores.device)
    else:
        stage_weights = torch.as_tensor(position_weights, dtype=scores.dtype, device=scores.device)
        if stage_weights.ndim != 1 or stage_weights.shape[0] < effective_stages:
            raise ValueError(
                f"position_weights must be 1D with length >= {effective_stages}, "
                f"got shape {tuple(stage_weights.shape)}"
            )
        if bool((stage_weights[:effective_stages] < 0).any()):
            raise ValueError("position_weights must be non-negative")

    available = mask.clone()
    clean_scores = torch.where(mask, scores, torch.zeros_like(scores))
    seen_inactive = torch.zeros(batch_size, dtype=torch.bool, device=scores.device)
    sample_nll = torch.zeros(batch_size, dtype=scores.dtype, device=scores.device)

    for stage in range(effective_stages):
        step_idx = rankings_long[:, stage]
        active = step_idx >= 0
        if bool((seen_inactive & active).any()):
            raise ValueError(
                f"Ranking has a non-negative index after a padded (< 0) entry at stage {stage}."
            )
        seen_inactive = seen_inactive | (~active)
        if not bool(active.any()):
            continue

        active_idx = step_idx[active]
        if bool(((active_idx < 0) | (active_idx >= max_items)).any()):
            raise ValueError(f"Ranking index out of bounds [0, {max_items}) at stage {stage}.")

        safe_idx = step_idx.clamp(min=0, max=max(max_items - 1, 0))
        chosen_available = available.gather(1, safe_idx.unsqueeze(1)).squeeze(1)
        if bool((~chosen_available[active]).any()):
            raise ValueError(
                f"Ranking at stage {stage} references a masked-out or duplicate item index."
            )

        # Zero out inactive rows before logsumexp/gather so -inf in masked slots
        # (including non-contiguous masks or all-masked rows) never produces NaN.
        active_col = active.unsqueeze(1)
        stage_scores = torch.where(active_col, clean_scores, torch.zeros_like(clean_scores))
        effective_available = available | (~active_col)
        masked_scores = stage_scores.masked_fill(~effective_available, -torch.inf)
        log_denom = torch.logsumexp(masked_scores, dim=1)
        chosen_score = stage_scores.gather(1, safe_idx.unsqueeze(1)).squeeze(1)

        step_nll = (log_denom - chosen_score) * active.to(scores.dtype)
        sample_nll = sample_nll + stage_weights[stage] * step_nll

        used_now = torch.zeros_like(available).scatter(
            1, safe_idx.unsqueeze(1), active_col
        )
        available = available & ~used_now

    if reduction == "none":
        return sample_nll
    if reduction == "sum":
        return sample_nll.sum()
    if batch_size == 0:
        return sample_nll.sum()
    return sample_nll.mean()


def win_probs(scores: Tensor, item_mask: Tensor | None = None) -> Tensor:
    """Compute exact 1st-place probabilities under the Plackett-Luce model."""
    scores_2d, mask_2d, squeeze_batch = _prepare_scores_2d(scores, item_mask)
    has_valid = mask_2d.any(dim=1, keepdim=True)
    clean_scores = torch.where(mask_2d, scores_2d, torch.zeros_like(scores_2d))
    safe_mask = mask_2d | (~has_valid)
    masked_scores = clean_scores.masked_fill(~safe_mask, -torch.inf)
    probs = torch.softmax(masked_scores, dim=1) * mask_2d.to(scores_2d.dtype)
    return probs.squeeze(0) if squeeze_batch else probs


def ordered_subset_prob(
    scores: Tensor,
    order: Sequence[int] | Tensor,
    item_mask: Tensor | None = None,
) -> Tensor:
    """Compute the exact probability of observing an ordered top-k prefix.

    Unlike slicing only the queried items, every stage normalizes over **all**
    remaining valid items in each sample's pool.

    Args:
        scores: Tensor of shape ``(batch_size, max_items)`` or ``(max_items,)``.
        order: 1D sequence/tensor of length ``k`` (broadcast across batch) or
            2D tensor of shape ``(batch_size, k)`` specifying the exact top-k item indices.
        item_mask: Optional mask of valid candidate items.

    Returns:
        1D tensor of shape ``(batch_size,)`` (or scalar tensor if ``scores`` is 1D)
        containing probabilities in ``[0, 1]``. Samples where ``order`` contains an
        out-of-bounds, masked-out, or duplicate item receive probability ``0.0``.
    """
    scores_2d, mask_2d, squeeze_batch = _prepare_scores_2d(scores, item_mask)
    batch_size, max_items = scores_2d.shape

    order_tensor = torch.as_tensor(order, dtype=torch.long, device=scores_2d.device)
    if order_tensor.ndim == 1:
        order_2d = order_tensor.unsqueeze(0).expand(batch_size, -1)
    elif order_tensor.ndim == 2 and order_tensor.shape[0] == batch_size:
        order_2d = order_tensor
    else:
        raise ValueError(
            f"order must have shape (k,) or ({batch_size}, k), got {tuple(order_tensor.shape)}"
        )

    k = order_2d.shape[1]
    if k == 0:
        ones = torch.ones(batch_size, dtype=scores_2d.dtype, device=scores_2d.device)
        return ones.squeeze(0) if squeeze_batch else ones
    if max_items == 0:
        zeros = torch.zeros(batch_size, dtype=scores_2d.dtype, device=scores_2d.device)
        return zeros.squeeze(0) if squeeze_batch else zeros

    available = mask_2d.clone()
    clean_scores = torch.where(mask_2d, scores_2d, torch.zeros_like(scores_2d))
    valid_row = torch.ones(batch_size, dtype=torch.bool, device=scores_2d.device)
    log_prob = torch.zeros(batch_size, dtype=scores_2d.dtype, device=scores_2d.device)

    for stage in range(k):
        idx = order_2d[:, stage]
        in_bounds = (idx >= 0) & (idx < max_items)
        safe_idx = idx.clamp(min=0, max=max(max_items - 1, 0))
        is_avail = in_bounds & available.gather(1, safe_idx.unsqueeze(1)).squeeze(1)
        valid_row = valid_row & is_avail

        valid_col = valid_row.unsqueeze(1)
        stage_scores = torch.where(valid_col, clean_scores, torch.zeros_like(clean_scores))
        effective_available = available | (~valid_col)
        masked_scores = stage_scores.masked_fill(~effective_available, -torch.inf)
        log_denom = torch.logsumexp(masked_scores, dim=1)
        chosen_score = stage_scores.gather(1, safe_idx.unsqueeze(1)).squeeze(1)

        step_log_prob = (chosen_score - log_denom) * valid_row.to(scores_2d.dtype)
        log_prob = log_prob + step_log_prob

        used_now = torch.zeros_like(available).scatter(
            1, safe_idx.unsqueeze(1), valid_col
        )
        available = available & ~used_now

    probs = torch.where(valid_row, torch.exp(log_prob), torch.zeros_like(log_prob))
    return probs.squeeze(0) if squeeze_batch else probs


def unordered_subset_prob(
    scores: Tensor,
    subset: Sequence[int] | Tensor,
    item_mask: Tensor | None = None,
) -> Tensor:
    """Compute the exact probability that ``subset`` occupies the top ``k`` positions in any order.

    Sums ``ordered_subset_prob`` across all ``k!`` permutations of ``subset`` (supported for
    ``1 <= k <= 6``). If ``subset`` contains duplicate indices, returns ``0.0`` for that row.
    """
    scores_2d, mask_2d, squeeze_batch = _prepare_scores_2d(scores, item_mask)
    batch_size = scores_2d.shape[0]

    subset_tensor = torch.as_tensor(subset, dtype=torch.long, device=scores_2d.device)
    if subset_tensor.ndim == 1:
        subset_2d = subset_tensor.unsqueeze(0).expand(batch_size, -1)
    elif subset_tensor.ndim == 2 and subset_tensor.shape[0] == batch_size:
        subset_2d = subset_tensor
    else:
        raise ValueError(
            f"subset must have shape (k,) or ({batch_size}, k), got {tuple(subset_tensor.shape)}"
        )

    k = subset_2d.shape[1]
    if k == 0 or k > 6:
        raise ValueError(f"unordered_subset_prob supports 1 <= k <= 6, got k={k}")

    # Rows with duplicate indices in `subset` cannot form a valid k-item set.
    sorted_subset, _ = torch.sort(subset_2d, dim=1)
    has_duplicates = (
        (sorted_subset[:, 1:] == sorted_subset[:, :-1]).any(dim=1)
        if k > 1
        else torch.zeros(batch_size, dtype=torch.bool, device=scores_2d.device)
    )

    total_prob = torch.zeros(batch_size, dtype=scores_2d.dtype, device=scores_2d.device)
    for perm in itertools.permutations(range(k)):
        perm_order = subset_2d[:, list(perm)]
        total_prob = total_prob + ordered_subset_prob(scores_2d, perm_order, item_mask=mask_2d)

    total_prob = torch.where(has_duplicates, torch.zeros_like(total_prob), total_prob)
    return total_prob.squeeze(0) if squeeze_batch else total_prob


def sample_rankings(
    scores: Tensor,
    n_samples: int = 10_000,
    item_mask: Tensor | None = None,
    top_k: int | None = None,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Draw exact Plackett-Luce ranking samples via the vectorized Gumbel-Max trick.

    Adding i.i.d. ``Gumbel(0, 1)`` noise to log-utilities and sorting descending is
    mathematically equivalent to sequential Plackett-Luce sampling without replacement.

    Args:
        scores: Tensor of shape ``(batch_size, max_items)`` or ``(max_items,)``.
        n_samples: Number of Monte Carlo permutations to draw per list.
        item_mask: Optional mask of valid items.
        top_k: Optional cutoff returning only the top ``k`` sampled items per draw.
        generator: Optional ``torch.Generator`` for deterministic sampling.

    Returns:
        Integer tensor of shape ``(batch_size, n_samples, k_eff)`` (or ``(n_samples, k_eff)``
        if ``scores`` is 1D), with ``-1`` in positions exceeding a row's valid item count.
    """
    if n_samples <= 0:
        raise ValueError(f"n_samples must be positive, got {n_samples}")
    if top_k is not None and top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}")

    scores_2d, mask_2d, squeeze_batch = _prepare_scores_2d(scores, item_mask)
    batch_size, max_items = scores_2d.shape
    k_eff = min(max_items, top_k) if top_k is not None else max_items

    eps = torch.finfo(scores_2d.dtype).eps
    uniform = torch.empty(
        (batch_size, n_samples, max_items),
        dtype=scores_2d.dtype,
        device=scores_2d.device,
    ).uniform_(eps, 1.0 - eps, generator=generator)
    gumbel = -torch.log(-torch.log(uniform))

    perturbed = scores_2d.unsqueeze(1) + gumbel
    perturbed = perturbed.masked_fill(~mask_2d.unsqueeze(1), -torch.inf)
    sampled_indices = torch.topk(perturbed, k=k_eff, dim=-1).indices

    valid_counts = mask_2d.sum(dim=1)  # (batch_size,)
    rank_positions = torch.arange(k_eff, device=scores_2d.device).view(1, 1, k_eff)
    invalid_slots = rank_positions >= valid_counts.view(batch_size, 1, 1)
    sampled_indices = sampled_indices.masked_fill(invalid_slots, -1)

    return sampled_indices.squeeze(0) if squeeze_batch else sampled_indices


def subset_in_top_k_prob(
    scores: Tensor,
    subset: Sequence[int] | Tensor,
    top_k: int,
    n_samples: int = 20_000,
    item_mask: Tensor | None = None,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Probability that every item in ``subset`` finishes within the top ``top_k`` ranks.

    Uses exact enumeration when ``len(subset) == top_k <= 6``; otherwise uses
    vectorized Gumbel-Max Monte Carlo sampling.
    """
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}")

    scores_2d, mask_2d, squeeze_batch = _prepare_scores_2d(scores, item_mask)
    batch_size, max_items = scores_2d.shape

    subset_tensor = torch.as_tensor(subset, dtype=torch.long, device=scores_2d.device)
    if subset_tensor.ndim == 1:
        subset_2d = subset_tensor.unsqueeze(0).expand(batch_size, -1)
    elif subset_tensor.ndim == 2 and subset_tensor.shape[0] == batch_size:
        subset_2d = subset_tensor
    else:
        raise ValueError(
            f"subset must have shape (m,) or ({batch_size}, m), got {tuple(subset_tensor.shape)}"
        )

    m = subset_2d.shape[1]
    if m == 0 or m > top_k:
        raise ValueError(f"Expected 1 <= len(subset) <= top_k ({top_k}), got len(subset)={m}")

    if m == top_k and m <= 6:
        probs = unordered_subset_prob(scores_2d, subset_2d, item_mask=mask_2d)
        return probs.squeeze(0) if squeeze_batch else probs

    if max_items == 0:
        zeros = torch.zeros(batch_size, dtype=scores_2d.dtype, device=scores_2d.device)
        return zeros.squeeze(0) if squeeze_batch else zeros

    # Validate bounds, mask membership, and uniqueness per row.
    # Note: if a row has fewer than top_k valid items (n_valid < top_k) and all m <= n_valid
    # items in `subset` are distinct valid items, every item in `subset` is guaranteed to
    # place within the top n_valid <= top_k ranks (probability 1.0).
    in_bounds = ((subset_2d >= 0) & (subset_2d < max_items)).all(dim=1)
    safe_subset = subset_2d.clamp(min=0, max=max(max_items - 1, 0))
    in_mask = mask_2d.gather(1, safe_subset).all(dim=1)
    sorted_subset, _ = torch.sort(subset_2d, dim=1)
    no_dups = (
        (sorted_subset[:, 1:] != sorted_subset[:, :-1]).all(dim=1)
        if m > 1
        else torch.ones(batch_size, dtype=torch.bool, device=scores_2d.device)
    )
    valid_row = in_bounds & in_mask & no_dups

    k_eff = min(top_k, max_items)
    draws = sample_rankings(
        scores_2d,
        n_samples=n_samples,
        item_mask=mask_2d,
        top_k=k_eff,
        generator=generator,
    )  # (B, S, k_eff)

    # Check whether every item in subset_2d appears in each sampled top-k draw.
    matches = (draws.unsqueeze(-1) == safe_subset.unsqueeze(1).unsqueeze(2)).any(dim=2)  # (B, S, m)
    all_present = matches.all(dim=-1)  # (B, S)
    probs = all_present.to(scores_2d.dtype).mean(dim=1)
    probs = torch.where(valid_row, probs, torch.zeros_like(probs))
    return probs.squeeze(0) if squeeze_batch else probs


def marginal_rank_probs(
    scores: Tensor,
    top_k: int | None = None,
    n_samples: int = 10_000,
    item_mask: Tensor | None = None,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Estimate marginal rank probabilities ``P(item i finishes at rank r)``.

    Rank 1 (index 0) is always computed analytically via ``win_probs``; ranks ``2..K``
    use Gumbel-Max Monte Carlo sampling.

    Returns:
        Tensor of shape ``(batch_size, max_items, K)`` (or ``(max_items, K)`` if 1D input).
    """
    scores_2d, mask_2d, squeeze_batch = _prepare_scores_2d(scores, item_mask)
    batch_size, max_items = scores_2d.shape
    k_eff = min(max_items, top_k) if top_k is not None else max_items
    if k_eff <= 0:
        raise ValueError(f"Effective top_k must be positive, got {k_eff}")

    out = torch.zeros(
        (batch_size, max_items, k_eff),
        dtype=scores_2d.dtype,
        device=scores_2d.device,
    )
    out[:, :, 0] = win_probs(scores_2d, item_mask=mask_2d)

    if k_eff > 1:
        draws = sample_rankings(
            scores_2d,
            n_samples=n_samples,
            item_mask=mask_2d,
            top_k=k_eff,
            generator=generator,
        )  # (B, S, k_eff)
        weight = 1.0 / float(n_samples)
        for rank_idx in range(1, k_eff):
            idx_at_rank = draws[:, :, rank_idx]  # (B, S)
            valid_draw = idx_at_rank >= 0
            safe_idx = idx_at_rank.clamp(min=0)
            src = valid_draw.to(scores_2d.dtype) * weight
            counts = torch.zeros(
                (batch_size, max_items), dtype=scores_2d.dtype, device=scores_2d.device
            )
            counts.scatter_add_(1, safe_idx, src)
            out[:, :, rank_idx] = counts * mask_2d.to(scores_2d.dtype)

    return out.squeeze(0) if squeeze_batch else out
