"""Mathematical invariant, autograd, and calibration unit tests for Plackett-Luce."""

from __future__ import annotations

import itertools
import math

import pytest
import torch
import torch.nn.functional as F

from plackett_luce.backbones import SetContextScorer
from plackett_luce.calibration import TemperatureScaler
from plackett_luce.functional import (
    marginal_rank_probs,
    ordered_subset_prob,
    plackett_luce_nll,
    sample_rankings,
    subset_in_top_k_prob,
    unordered_subset_prob,
    win_probs,
)


# ---------------------------------------------------------------------------
# 1. Special-Case Equivalence
# ---------------------------------------------------------------------------
def test_top1_equivalence_with_cross_entropy() -> None:
    gen = torch.Generator().manual_seed(101)
    scores = torch.randn((16, 6), generator=gen, dtype=torch.float64)
    rankings = sample_rankings(scores, n_samples=1, generator=gen).squeeze(1)

    for reduction in ("none", "mean", "sum"):
        pl_loss = plackett_luce_nll(scores, rankings, top_k=1, reduction=reduction)
        ce_loss = F.cross_entropy(scores, rankings[:, 0], reduction=reduction)
        assert torch.allclose(pl_loss, ce_loss, atol=1e-12, rtol=1e-12)

    # Variable-length / non-contiguous masked version
    mask = torch.tensor(
        [
            [True, False, True, True, False, True],
            [False, True, True, False, True, False],
        ],
        dtype=torch.bool,
    )
    scores_m = scores[:2]
    rankings_m = torch.tensor([[2, 0, 5, -1], [4, 1, 2, -1]], dtype=torch.long)
    pl_masked = plackett_luce_nll(scores_m, rankings_m, item_mask=mask, top_k=1, reduction="none")

    for row in range(2):
        valid_idx = torch.nonzero(mask[row], as_tuple=False).squeeze(1)
        sub_scores = scores_m[row, valid_idx].unsqueeze(0)
        target_pos = torch.nonzero(valid_idx == rankings_m[row, 0], as_tuple=False).squeeze()
        ce_row = F.cross_entropy(sub_scores, target_pos.unsqueeze(0))
        assert math.isclose(float(pl_masked[row].item()), float(ce_row.item()), abs_tol=1e-12)


def test_two_item_equivalence_with_bradley_terry_bce() -> None:
    gen = torch.Generator().manual_seed(102)
    scores = torch.randn((20, 2), generator=gen, dtype=torch.float64)
    rankings = sample_rankings(scores, n_samples=1, generator=gen).squeeze(1)

    pl_nll = plackett_luce_nll(scores, rankings, reduction="none")
    s_win = scores.gather(1, rankings[:, 0:1]).squeeze(1)
    s_lose = scores.gather(1, rankings[:, 1:2]).squeeze(1)
    bce = F.binary_cross_entropy_with_logits(
        s_win - s_lose, torch.ones_like(s_win), reduction="none"
    )
    assert torch.allclose(pl_nll, bce, atol=1e-12, rtol=1e-12)

    # Padded 2-item group inside 5 slots with non-contiguous mask
    padded_scores = torch.tensor([[99.0, 1.4, -88.0, -0.7, 42.0]], dtype=torch.float64)
    mask = torch.tensor([[False, True, False, True, False]])
    padded_rank = torch.tensor([[3, 1, -1, -1, -1]], dtype=torch.long)
    pl_pad = plackett_luce_nll(padded_scores, padded_rank, item_mask=mask)
    bce_pad = F.binary_cross_entropy_with_logits(
        torch.tensor([-0.7 - 1.4], dtype=torch.float64),
        torch.ones(1, dtype=torch.float64),
    )
    assert torch.allclose(pl_pad, bce_pad.squeeze(), atol=1e-12, rtol=1e-12)


# ---------------------------------------------------------------------------
# 2. Exact Permutation & Subset Probability Sum-to-One
# ---------------------------------------------------------------------------
def test_exact_permutation_and_subset_probabilities_sum_to_one() -> None:
    scores = torch.tensor([1.3, -0.4, 0.7, -1.1], dtype=torch.float64)
    m = 4

    # Full m! permutations via exp(-NLL)
    all_perms = torch.tensor(list(itertools.permutations(range(m), m)), dtype=torch.long)
    expanded_scores = scores.unsqueeze(0).expand(all_perms.shape[0], -1)
    full_nlls = plackett_luce_nll(expanded_scores, all_perms, reduction="none")
    assert math.isclose(float(torch.exp(-full_nlls).sum().item()), 1.0, abs_tol=1e-12)

    # Partial m! / (m - k)! permutations for top_k = 3 and top_k = 2
    for k in (2, 3):
        k_perms_list = [list(p) + [-1] * (m - k) for p in itertools.permutations(range(m), k)]
        k_perms = torch.tensor(k_perms_list, dtype=torch.long)
        exp_scores = scores.unsqueeze(0).expand(k_perms.shape[0], -1)
        k_nlls = plackett_luce_nll(exp_scores, k_perms, top_k=k, reduction="none")
        assert math.isclose(float(torch.exp(-k_nlls).sum().item()), 1.0, abs_tol=1e-12)

    # Non-contiguous masked 4 valid items inside 7 slots
    padded_scores = torch.tensor(
        [-torch.inf, 1.3, -0.4, -torch.inf, 0.7, -1.1, -torch.inf], dtype=torch.float64
    )
    mask = torch.tensor([False, True, True, False, True, True, False])
    valid_ids = [1, 2, 4, 5]

    masked_perms = torch.tensor(list(itertools.permutations(valid_ids, 3)), dtype=torch.long)
    exp_pad_scores = padded_scores.unsqueeze(0).expand(masked_perms.shape[0], -1)
    exp_mask = mask.unsqueeze(0).expand(masked_perms.shape[0], -1)
    masked_nlls = plackett_luce_nll(
        exp_pad_scores, masked_perms, item_mask=exp_mask, top_k=3, reduction="none"
    )
    assert math.isclose(float(torch.exp(-masked_nlls).sum().item()), 1.0, abs_tol=1e-12)

    # Unordered subset probabilities sum to 1 across all C(m, k) subsets
    for k in (2, 3):
        subset_sum = sum(
            float(unordered_subset_prob(scores, comb).item())
            for comb in itertools.combinations(range(m), k)
        )
        assert math.isclose(subset_sum, 1.0, abs_tol=1e-12)

        masked_subset_sum = sum(
            float(unordered_subset_prob(padded_scores, comb, item_mask=mask).item())
            for comb in itertools.combinations(valid_ids, k)
        )
        assert math.isclose(masked_subset_sum, 1.0, abs_tol=1e-12)


def test_marginal_and_single_item_top_k_consistency_and_doubly_stochastic() -> None:
    scores = torch.tensor([1.1, 0.4, -0.2, -0.9], dtype=torch.float64)
    gen = torch.Generator().manual_seed(2024)

    # Exact rank probabilities by enumerating all 4! permutations
    exact_top3_inclusion = torch.zeros(4, dtype=torch.float64)
    for perm in itertools.permutations(range(4), 4):
        p = float(ordered_subset_prob(scores, perm).item())
        for r in range(3):
            exact_top3_inclusion[perm[r]] += p

    marginals = marginal_rank_probs(scores, top_k=3, n_samples=50_000, generator=gen)
    marginal_top3_sum = marginals.sum(dim=-1)
    assert torch.allclose(marginal_top3_sum, exact_top3_inclusion, atol=8e-3)

    for item_i in range(4):
        p_in_top3 = subset_in_top_k_prob(
            scores, [item_i], top_k=3, n_samples=50_000, generator=gen
        )
        assert math.isclose(
            float(p_in_top3.item()), float(exact_top3_inclusion[item_i].item()), abs_tol=8e-3
        )

    # Variable-length masked doubly-stochastic check on full marginal_rank_probs
    batch_scores = torch.tensor(
        [
            [1.0, -99.0, 0.2, -0.5, 50.0],
            [0.8, 0.3, -0.1, -0.6, 0.0],
        ],
        dtype=torch.float64,
    )
    batch_mask = torch.tensor(
        [
            [True, False, True, True, False],  # 3 valid items
            [True, True, True, True, True],  # 5 valid items
        ]
    )
    batch_marg = marginal_rank_probs(
        batch_scores, n_samples=40_000, item_mask=batch_mask, generator=gen
    )
    assert batch_marg.shape == (2, 5, 5)

    # Row 0: 3 valid items -> ranks 0..2 sum to 1 across items; ranks 3..4 are all 0
    assert torch.allclose(
        batch_marg[0, :, :3].sum(dim=0), torch.ones(3, dtype=torch.float64), atol=1e-2
    )
    assert torch.all(batch_marg[0, :, 3:] == 0.0)
    assert torch.all(batch_marg[0, ~batch_mask[0], :] == 0.0)
    assert torch.allclose(
        batch_marg[0, batch_mask[0], :3].sum(dim=1),
        torch.ones(3, dtype=torch.float64),
        atol=1e-2,
    )

    # Row 1: 5 valid items -> doubly stochastic 5x5
    assert torch.allclose(
        batch_marg[1].sum(dim=0), torch.ones(5, dtype=torch.float64), atol=1e-2
    )
    assert torch.allclose(
        batch_marg[1].sum(dim=1), torch.ones(5, dtype=torch.float64), atol=1e-2
    )


# ---------------------------------------------------------------------------
# 3. top_k Boundary & position_weights Equivalence
# ---------------------------------------------------------------------------
def test_top_k_boundary_and_position_weights_invariants() -> None:
    scores = torch.tensor(
        [[1.4, -0.3, 0.6, -0.8], [0.2, 0.9, -0.5, 0.1]], dtype=torch.float64
    )
    rankings = torch.tensor([[0, 2, 1, 3], [1, 0, 3, 2]], dtype=torch.long)

    loss_m_minus_1 = plackett_luce_nll(scores, rankings, top_k=3, reduction="none")
    loss_m = plackett_luce_nll(scores, rankings, top_k=4, reduction="none")
    loss_none = plackett_luce_nll(scores, rankings, top_k=None, reduction="none")
    assert torch.allclose(loss_m_minus_1, loss_m, atol=1e-12, rtol=1e-12)
    assert torch.allclose(loss_m, loss_none, atol=1e-12, rtol=1e-12)

    # Variable-length masked boundary: row 0 has 3 valid items, so top_k=2 == top_k=None
    mask_var = torch.tensor([[True, True, True, False], [True, True, True, False]])
    rank_var = torch.tensor([[2, 0, 1, -1], [1, 2, 0, -1]], dtype=torch.long)
    assert torch.allclose(
        plackett_luce_nll(scores, rank_var, item_mask=mask_var, top_k=2, reduction="none"),
        plackett_luce_nll(scores, rank_var, item_mask=mask_var, top_k=None, reduction="none"),
        atol=1e-12,
    )

    # position_weights=[1, 0, 0, 0] matches top_k=1 in value and gradient
    s_pw = scores.clone().requires_grad_(True)
    s_k1 = scores.clone().requires_grad_(True)
    loss_pw = plackett_luce_nll(s_pw, rankings, position_weights=[1.0, 0.0, 0.0, 0.0])
    loss_k1 = plackett_luce_nll(s_k1, rankings, top_k=1)
    loss_pw.backward()
    loss_k1.backward()
    assert torch.allclose(loss_pw.detach(), loss_k1.detach(), atol=1e-12)
    assert s_pw.grad is not None and s_k1.grad is not None
    assert torch.allclose(s_pw.grad, s_k1.grad, atol=1e-12)

    # Scaling position_weights by c > 0 scales NLL and gradients by c
    c = 2.75
    base_w = [1.0, 0.6, 0.3]
    scaled_w = [c * w for w in base_w]
    s_base = scores.clone().requires_grad_(True)
    s_scaled = scores.clone().requires_grad_(True)
    l_base = plackett_luce_nll(s_base, rankings, top_k=3, position_weights=base_w)
    l_scaled = plackett_luce_nll(s_scaled, rankings, top_k=3, position_weights=scaled_w)
    l_base.backward()
    l_scaled.backward()
    assert torch.allclose(l_scaled.detach(), c * l_base.detach(), atol=1e-12)
    assert s_base.grad is not None and s_scaled.grad is not None
    assert torch.allclose(s_scaled.grad, c * s_base.grad, atol=1e-12)


# ---------------------------------------------------------------------------
# 4. Shift Invariance & Item-Order Equivariance (including SetContextScorer)
# ---------------------------------------------------------------------------
def test_shift_invariance_and_column_permutation_equivariance() -> None:
    base_scores = torch.tensor(
        [[1.2, -0.5, 0.3, 0.8, -99.0], [-0.4, 0.9, 1.5, -0.1, 0.2]],
        dtype=torch.float64,
    )
    mask = torch.tensor([[True, True, True, True, False], [True, True, True, True, True]])
    rankings = torch.tensor([[3, 0, 2, -1, -1], [2, 1, 4, 3, -1]], dtype=torch.long)
    shifts = torch.tensor([[17.5], [-23.25]], dtype=torch.float64)

    s1 = base_scores.clone().requires_grad_(True)
    s2 = (base_scores + shifts).detach().requires_grad_(True)

    nll1 = plackett_luce_nll(s1, rankings, item_mask=mask, reduction="none")
    nll2 = plackett_luce_nll(s2, rankings, item_mask=mask, reduction="none")
    assert torch.allclose(nll1.detach(), nll2.detach(), atol=1e-12)

    nll1.sum().backward()
    nll2.sum().backward()
    assert s1.grad is not None and s2.grad is not None
    assert torch.allclose(s1.grad, s2.grad, atol=1e-12)

    # Permute item columns and remap ranking indices
    perm = torch.tensor([3, 1, 4, 0, 2], dtype=torch.long)
    inv_perm = torch.argsort(perm)
    perm_scores = base_scores[:, perm]
    perm_mask = mask[:, perm]
    remapped_rankings = torch.where(rankings >= 0, inv_perm[rankings.clamp(min=0)], -1)

    nll_perm = plackett_luce_nll(
        perm_scores, remapped_rankings, item_mask=perm_mask, reduction="none"
    )
    assert torch.allclose(nll1.detach(), nll_perm, atol=1e-12)


def test_set_context_scorer_permutation_equivariance_and_padding_invariance() -> None:
    torch.manual_seed(303)
    scorer = SetContextScorer(
        input_dim=4, d_model=16, num_heads=4, num_layers=2, dropout=0.0
    ).to(dtype=torch.float64)
    scorer.eval()

    x = torch.randn((2, 5, 4), dtype=torch.float64)
    mask = torch.tensor([[True, True, True, False, True], [True, True, True, True, True]])

    perm = torch.tensor([2, 4, 0, 3, 1], dtype=torch.long)
    out_orig = scorer(x, item_mask=mask)
    out_perm = scorer(x[:, perm, :], item_mask=mask[:, perm])
    assert torch.allclose(out_orig[:, perm], out_perm, atol=1e-12)

    # Appending masked dummy items with arbitrary large features does not affect valid items
    dummy_feats = torch.full((2, 3, 4), 123.45, dtype=torch.float64)
    dummy_mask = torch.zeros((2, 3), dtype=torch.bool)
    x_padded = torch.cat([x, dummy_feats], dim=1)
    mask_padded = torch.cat([mask, dummy_mask], dim=1)

    out_padded = scorer(x_padded, item_mask=mask_padded)
    assert torch.allclose(out_orig[mask], out_padded[:, :5][mask], atol=1e-12)


# ---------------------------------------------------------------------------
# 5. Padding & Masking Invariance (Trailing & Non-Contiguous, -inf & Extreme)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("invalid_fill", [-torch.inf, 1e6, -1e6])
def test_padding_and_non_contiguous_mask_autograd_invariance(invalid_fill: float) -> None:
    raw4 = torch.tensor([[0.8, -0.4, 1.3, 0.2]], dtype=torch.float64, requires_grad=True)
    rank4 = torch.tensor([[2, 0, 3, 1]], dtype=torch.long)
    loss4 = plackett_luce_nll(raw4, rank4, top_k=3)
    loss4.backward()
    assert raw4.grad is not None

    # Trailing padding (4 -> 6 items)
    trail_data = torch.tensor(
        [[0.8, -0.4, 1.3, 0.2, invalid_fill, invalid_fill]],
        dtype=torch.float64,
        requires_grad=True,
    )
    trail_mask = torch.tensor([[True, True, True, True, False, False]])
    trail_rank = torch.tensor([[2, 0, 3, 1, -1, -1]], dtype=torch.long)
    loss_trail = plackett_luce_nll(trail_data, trail_rank, item_mask=trail_mask, top_k=3)
    loss_trail.backward()

    assert torch.allclose(loss4.detach(), loss_trail.detach(), atol=1e-12)
    assert trail_data.grad is not None
    assert not torch.isnan(trail_data.grad).any()
    assert torch.allclose(raw4.grad[0], trail_data.grad[0, :4], atol=1e-12)
    assert torch.all(trail_data.grad[0, 4:] == 0.0)

    # Non-contiguous padding: valid items at indices [1, 2, 4, 5], masked at [0, 3]
    noncontig_data = torch.tensor(
        [[invalid_fill, 0.8, -0.4, invalid_fill, 1.3, 0.2]],
        dtype=torch.float64,
        requires_grad=True,
    )
    noncontig_mask = torch.tensor([[False, True, True, False, True, True]])
    # Remap [2, 0, 3, 1] -> valid positions [1, 2, 4, 5] => [4, 1, 5, 2]
    noncontig_rank = torch.tensor([[4, 1, 5, 2, -1, -1]], dtype=torch.long)
    loss_nc = plackett_luce_nll(noncontig_data, noncontig_rank, item_mask=noncontig_mask, top_k=3)
    loss_nc.backward()

    assert torch.allclose(loss4.detach(), loss_nc.detach(), atol=1e-12)
    assert noncontig_data.grad is not None
    assert not torch.isnan(noncontig_data.grad).any()
    assert torch.allclose(raw4.grad[0], noncontig_data.grad[0, [1, 2, 4, 5]], atol=1e-12)
    assert float(noncontig_data.grad[0, 0].item()) == 0.0
    assert float(noncontig_data.grad[0, 3].item()) == 0.0


# ---------------------------------------------------------------------------
# 6. Autograd gradcheck, Analytical Gradient Identity & Extreme Logits
# ---------------------------------------------------------------------------
def test_autograd_gradcheck_on_loss_and_exact_probabilities() -> None:
    scores = torch.tensor(
        [[0.7, -0.3, 1.1, 0.2], [-0.5, 0.4, 0.9, -0.1]],
        dtype=torch.float64,
        requires_grad=True,
    )
    mask = torch.tensor([[True, False, True, True], [True, True, True, False]])
    rankings = torch.tensor([[2, 0, -1], [2, 1, 0]], dtype=torch.long)

    assert torch.autograd.gradcheck(
        lambda s: plackett_luce_nll(s, rankings, top_k=2, reduction="none"),
        (scores,),
        eps=1e-6,
        atol=1e-8,
    )
    assert torch.autograd.gradcheck(
        lambda s: plackett_luce_nll(s, rankings, item_mask=mask, reduction="none"),
        (scores,),
        eps=1e-6,
        atol=1e-8,
    )
    assert torch.autograd.gradcheck(
        lambda s: win_probs(s),
        (scores,),
        eps=1e-6,
        atol=1e-8,
    )
    assert torch.autograd.gradcheck(
        lambda s: win_probs(s, item_mask=mask),
        (scores,),
        eps=1e-6,
        atol=1e-8,
    )
    order_2d = torch.tensor([[2, 3], [1, 0]], dtype=torch.long)
    subset_2d = torch.tensor([[2, 3], [1, 2]], dtype=torch.long)
    assert torch.autograd.gradcheck(
        lambda s: ordered_subset_prob(s, order_2d),
        (scores,),
        eps=1e-6,
        atol=1e-8,
    )
    assert torch.autograd.gradcheck(
        lambda s: ordered_subset_prob(s, order_2d, item_mask=mask),
        (scores,),
        eps=1e-6,
        atol=1e-8,
    )
    assert torch.autograd.gradcheck(
        lambda s: unordered_subset_prob(s, subset_2d),
        (scores,),
        eps=1e-6,
        atol=1e-8,
    )
    assert torch.autograd.gradcheck(
        lambda s: unordered_subset_prob(s, subset_2d, item_mask=mask),
        (scores,),
        eps=1e-6,
        atol=1e-8,
    )


def test_analytical_gradient_identity_and_zero_sum_per_group() -> None:
    scores = torch.tensor([[1.1, -0.4, 0.5, -99.0, 0.2]], dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([[True, True, True, False, True]])
    # Partial top-2 ranking out of 4 valid items {0, 1, 2, 4}: 1st=2, 2nd=0
    rankings = torch.tensor([[2, 0, -1, -1]], dtype=torch.long)

    loss = plackett_luce_nll(scores, rankings, item_mask=mask, top_k=2, reduction="sum")
    loss.backward()
    assert scores.grad is not None
    grad = scores.grad[0]

    # Stage 0 pool R_0 = {0, 1, 2, 4}; Stage 1 pool R_1 = {0, 1, 4}
    s_det = scores.detach()[0]
    r0_idx = torch.tensor([0, 1, 2, 4])
    r1_idx = torch.tensor([0, 1, 4])

    expected_grad = torch.zeros(5, dtype=torch.float64)
    expected_grad[r0_idx] += torch.softmax(s_det[r0_idx], dim=0)
    expected_grad[r1_idx] += torch.softmax(s_det[r1_idx], dim=0)
    expected_grad[2] -= 1.0
    expected_grad[0] -= 1.0

    assert torch.allclose(grad, expected_grad, atol=1e-12)
    assert math.isclose(float(grad[mask[0]].sum().item()), 0.0, abs_tol=1e-12)
    assert float(grad[3].item()) == 0.0


def test_extreme_logit_numerical_stability() -> None:
    for dtype, mag in ((torch.float64, 1000.0), (torch.float32, 80.0)):
        scores = torch.tensor(
            [[mag, 0.0, -mag, mag * 0.5], [-mag, mag, -mag * 0.5, 0.0]],
            dtype=dtype,
            requires_grad=True,
        )
        rankings = torch.tensor([[0, 3, 1, 2], [1, 3, 2, 0]], dtype=torch.long)
        loss = plackett_luce_nll(scores, rankings)
        assert torch.isfinite(loss)
        loss.backward()
        assert scores.grad is not None
        assert torch.all(torch.isfinite(scores.grad))

        wp = win_probs(scores)
        assert torch.all(torch.isfinite(wp))


# ---------------------------------------------------------------------------
# 7. TemperatureScaler Invariants
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("true_tau", [0.3, 1.0, 2.5])
def test_temperature_scaler_recovers_known_tau(true_tau: float) -> None:
    gen = torch.Generator().manual_seed(int(true_tau * 1000) + 17)
    s_star = torch.randn((12_000, 6), generator=gen, dtype=torch.float64)
    rankings = sample_rankings(s_star, n_samples=1, generator=gen).squeeze(1)

    scaled_scores = s_star * true_tau
    scaler = TemperatureScaler().fit(scaled_scores, rankings, top_k=3)
    rel_err = abs(scaler.temperature_ - true_tau) / true_tau
    assert rel_err < 0.05, f"Expected tau ~ {true_tau}, got {scaler.temperature_:.4f}"


def test_temperature_scaler_scale_equivariance_rank_preservation_and_ties() -> None:
    gen = torch.Generator().manual_seed(555)
    s_star = torch.randn((2_000, 5), generator=gen, dtype=torch.float64)
    rankings = sample_rankings(s_star, n_samples=1, generator=gen).squeeze(1)

    raw_scores = s_star * 1.4
    c = 3.2
    scaler_1 = TemperatureScaler().fit(raw_scores, rankings, top_k=3)
    scaler_c = TemperatureScaler().fit(c * raw_scores, rankings, top_k=3)

    assert math.isclose(scaler_c.temperature_, c * scaler_1.temperature_, rel_tol=1e-8)
    assert torch.allclose(
        scaler_1.transform(raw_scores), scaler_c.transform(c * raw_scores), atol=1e-8
    )

    # Strict rank preservation under positive temperature scaling
    order_before = torch.argsort(raw_scores, dim=-1, descending=True)
    order_after = torch.argsort(scaler_1.transform(raw_scores), dim=-1, descending=True)
    assert torch.equal(order_before, order_after)

    # Tied valid scores with -inf masked slots
    tied_mask = torch.tensor([[True, True, True, False, False]] * 32)
    tied_scores = torch.full((32, 5), 2.5, dtype=torch.float64).masked_fill(
        ~tied_mask, -torch.inf
    )
    tied_rankings = torch.tensor([[0, 1, 2, -1, -1]] * 32, dtype=torch.long)
    tied_scaler = TemperatureScaler(init_temperature=1.2).fit(
        tied_scores, tied_rankings, item_mask=tied_mask, top_k=2
    )
    assert math.isfinite(tied_scaler.temperature_) and tied_scaler.temperature_ > 0.0
    transformed = tied_scaler.transform(tied_scores)
    assert torch.all(torch.isfinite(transformed[tied_mask]))
    assert torch.all(torch.isneginf(transformed[~tied_mask]))
