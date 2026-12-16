"""Unit tests for stateless Plackett-Luce loss and probability functions."""

from __future__ import annotations

import itertools
import math

import pytest
import torch

from plackett_luce.functional import (
    marginal_rank_probs,
    ordered_subset_prob,
    plackett_luce_nll,
    sample_rankings,
    subset_in_top_k_prob,
    unordered_subset_prob,
    win_probs,
)


def test_plackett_luce_nll_matches_closed_form() -> None:
    scores = torch.tensor([[1.2, 0.4, -0.5]], dtype=torch.float64)
    rankings = torch.tensor([[1, 0, 2]], dtype=torch.long)

    # Stage 0: item 1 beats {0, 1, 2}; Stage 1: item 0 beats {0, 2}; Stage 2: item 2 alone (0)
    s0, s1, s2 = 1.2, 0.4, -0.5
    expected = -(
        (s1 - math.log(math.exp(s0) + math.exp(s1) + math.exp(s2)))
        + (s0 - math.log(math.exp(s0) + math.exp(s2)))
    )
    actual = plackett_luce_nll(scores, rankings)
    assert math.isclose(float(actual.item()), expected, rel_tol=1e-12, abs_tol=1e-12)


def test_padding_invariance_and_clean_gradients() -> None:
    raw_scores = torch.tensor([[0.9, -0.3, 1.5, 0.1]], dtype=torch.float64, requires_grad=True)
    raw_rankings = torch.tensor([[2, 0, 3, 1]], dtype=torch.long)
    loss_unpadded = plackett_luce_nll(raw_scores, raw_rankings, top_k=3)
    loss_unpadded.backward()
    assert raw_scores.grad is not None

    # Pad the same 4-item list out to 9 slots with extreme dummy values in padded slots
    padded_init = torch.tensor(
        [[0.9, -0.3, 1.5, 0.1, 99.0, -50.0, 12.0, 8.0, 0.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    item_mask = torch.tensor([[True, True, True, True, False, False, False, False, False]])
    padded_rankings = torch.tensor([[2, 0, 3, 1, -1, -1, -1, -1, -1]], dtype=torch.long)

    loss_padded = plackett_luce_nll(padded_init, padded_rankings, item_mask=item_mask, top_k=3)
    loss_padded.backward()

    assert torch.allclose(loss_unpadded.detach(), loss_padded.detach(), atol=1e-12)
    assert padded_init.grad is not None
    assert not torch.isnan(padded_init.grad).any()
    assert torch.allclose(raw_scores.grad[0], padded_init.grad[0, :4], atol=1e-12)
    assert torch.all(padded_init.grad[0, 4:] == 0.0)


def test_partial_ranking_keeps_unranked_valid_items_in_denominator() -> None:
    scores = torch.tensor([[1.0, 0.5, 0.0, -0.5]], dtype=torch.float64)
    item_mask = torch.ones((1, 4), dtype=torch.bool)
    # Only top 2 observed; items 1 and 3 are unranked valid entrants
    rankings = torch.tensor([[0, 2, -1, -1]], dtype=torch.long)

    denom_0 = math.log(sum(math.exp(x) for x in (1.0, 0.5, 0.0, -0.5)))
    denom_1 = math.log(sum(math.exp(x) for x in (0.5, 0.0, -0.5)))
    expected = (denom_0 - 1.0) + (denom_1 - 0.0)

    loss = plackett_luce_nll(scores, rankings, item_mask=item_mask)
    assert math.isclose(float(loss.item()), expected, rel_tol=1e-12)


def test_plackett_luce_nll_rejects_duplicate_or_masked_indices() -> None:
    scores = torch.zeros((1, 4))
    mask = torch.tensor([[True, True, True, False]])

    with pytest.raises(ValueError, match="masked-out or duplicate"):
        plackett_luce_nll(scores, torch.tensor([[0, 0, 1, -1]]), item_mask=mask)

    with pytest.raises(ValueError, match="masked-out or duplicate"):
        plackett_luce_nll(scores, torch.tensor([[0, 3, -1, -1]]), item_mask=mask)


def test_ordered_and_unordered_probabilities_normalize_over_full_field() -> None:
    scores = torch.tensor([1.1, 0.3, -0.2, 0.7, -99.0], dtype=torch.float64)
    mask = torch.tensor([True, True, True, True, False])

    # Ordered pairs over valid items {0, 1, 2, 3} must sum to 1.0
    pair_sum = 0.0
    for a, b in itertools.permutations(range(4), 2):
        p = float(ordered_subset_prob(scores, [a, b], item_mask=mask).item())
        assert 0.0 < p < 1.0
        pair_sum += p
    assert math.isclose(pair_sum, 1.0, rel_tol=1e-12, abs_tol=1e-12)

    # Full 4-permutations must sum to 1.0
    perm_sum = sum(
        float(ordered_subset_prob(scores, perm, item_mask=mask).item())
        for perm in itertools.permutations(range(4), 4)
    )
    assert math.isclose(perm_sum, 1.0, rel_tol=1e-12, abs_tol=1e-12)

    # Unordered top-3 set equals sum of its 6 permutations
    p_set = float(unordered_subset_prob(scores, [0, 2, 3], item_mask=mask).item())
    p_sum6 = sum(
        float(ordered_subset_prob(scores, perm, item_mask=mask).item())
        for perm in itertools.permutations([0, 2, 3])
    )
    assert math.isclose(p_set, p_sum6, rel_tol=1e-12, abs_tol=1e-12)

    # Masked-out item or duplicate returns 0.0 probability
    assert float(ordered_subset_prob(scores, [0, 4], item_mask=mask).item()) == 0.0
    assert float(unordered_subset_prob(scores, [1, 1], item_mask=mask).item()) == 0.0


def test_gumbel_sampling_matches_analytical_probabilities() -> None:
    scores = torch.tensor([1.2, 0.5, -0.1, -0.7], dtype=torch.float64)
    gen = torch.Generator().manual_seed(12345)

    # Exact P({0, 1} both in top 3) = sum over c in {2, 3} of P(top3 = {0, 1, c})
    exact_pair_in_top3 = float(
        unordered_subset_prob(scores, [0, 1, 2]).item()
        + unordered_subset_prob(scores, [0, 1, 3]).item()
    )
    mc_pair_in_top3 = float(
        subset_in_top_k_prob(scores, [0, 1], top_k=3, n_samples=40_000, generator=gen).item()
    )
    assert abs(mc_pair_in_top3 - exact_pair_in_top3) < 0.01

    # Marginal rank-1 column is exact win_probs; each rank column sums to 1 across valid items
    marginals = marginal_rank_probs(scores, top_k=4, n_samples=30_000, generator=gen)
    assert torch.allclose(marginals[:, 0], win_probs(scores), atol=1e-12)
    assert torch.allclose(marginals.sum(dim=0), torch.ones(4, dtype=torch.float64), atol=1e-2)
    assert torch.allclose(marginals.sum(dim=1), torch.ones(4, dtype=torch.float64), atol=1e-2)


def test_sample_rankings_marks_overflow_slots_with_minus_one() -> None:
    scores = torch.tensor([[1.0, 0.2, 0.0, 0.0]])
    mask = torch.tensor([[True, True, False, False]])
    gen = torch.Generator().manual_seed(7)
    draws = sample_rankings(scores, n_samples=50, item_mask=mask, top_k=3, generator=gen)
    assert draws.shape == (1, 50, 3)
    assert torch.all(draws[:, :, :2] >= 0)
    assert torch.all(draws[:, :, :2] < 2)
    assert torch.all(draws[:, :, 2] == -1)


def test_non_contiguous_mask_with_minus_inf_scores_has_clean_loss_and_grads() -> None:
    raw = torch.tensor(
        [[-5.0, 1.0, 2.0], [0.5, 0.2, 0.1]],
        dtype=torch.float64,
        requires_grad=True,
    )
    mask = torch.tensor([[False, True, True], [True, True, True]])
    # Simulate PlackettLuceModel.forward() setting masked items to -inf
    scores = raw.masked_fill(~mask, -torch.inf)
    rankings = torch.tensor([[1, 2, -1], [0, 1, 2]], dtype=torch.long)

    loss = plackett_luce_nll(scores, rankings, item_mask=mask)
    assert torch.isfinite(loss)
    loss.backward()
    assert raw.grad is not None
    assert torch.all(torch.isfinite(raw.grad))
    assert float(raw.grad[0, 0].item()) == 0.0


def test_plackett_luce_nll_rejects_non_trailing_padding() -> None:
    scores = torch.zeros((1, 3))
    with pytest.raises(ValueError, match="after a padded"):
        plackett_luce_nll(scores, torch.tensor([[0, -1, 1]]))


def test_win_probs_and_ordered_prob_handle_all_masked_rows_with_minus_inf() -> None:
    scores = torch.tensor(
        [[-torch.inf, -torch.inf], [1.0, 0.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    mask = torch.tensor([[False, False], [True, True]])

    wp = win_probs(scores, item_mask=mask)
    assert torch.all(torch.isfinite(wp))
    assert torch.all(wp[0] == 0.0)
    assert math.isclose(float(wp[1].sum().item()), 1.0, rel_tol=1e-12)

    op = ordered_subset_prob(scores, [0, 1], item_mask=mask)
    assert torch.all(torch.isfinite(op))
    assert float(op[0].item()) == 0.0
    op.sum().backward()
    assert scores.grad is not None
    assert torch.all(torch.isfinite(scores.grad))


def test_subset_in_top_k_prob_when_valid_count_below_top_k() -> None:
    # Only 3 valid items {0, 1, 2}; any valid subset of size <= 3 is certain to be in top-4.
    scores = torch.tensor([[1.0, 0.5, -0.2, -99.0, -99.0]], dtype=torch.float64)
    mask = torch.tensor([[True, True, True, False, False]])
    gen = torch.Generator().manual_seed(0)

    p = subset_in_top_k_prob(scores, [0, 2], top_k=4, n_samples=1000, item_mask=mask, generator=gen)
    assert math.isclose(float(p.item()), 1.0, rel_tol=1e-12)

    # Masked-out item still gets 0.0
    p_invalid = subset_in_top_k_prob(
        scores, [0, 3], top_k=4, n_samples=1000, item_mask=mask, generator=gen
    )
    assert float(p_invalid.item()) == 0.0
