"""Unit tests for PlackettLuceModel, scoring backbones, and EarlyStopper."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import Tensor, nn

from plackett_luce.backbones import LinearScorer, MLPScorer, SetContextScorer
from plackett_luce.datasets import generate_synthetic_rankings
from plackett_luce.model import PlackettLuceModel
from plackett_luce.utils import EarlyStopper


class _CustomBatchNormScorer(nn.Module):
    """User-defined custom nn.Module using BatchNorm1d (requires 2D flattened input)."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = self.net(x)
        return out


def test_early_stopper_validation_and_modes() -> None:
    with pytest.raises(ValueError, match="positive"):
        EarlyStopper(patience=0)
    with pytest.raises(ValueError, match="non-negative"):
        EarlyStopper(patience=3, min_delta=-0.01)

    stopper = EarlyStopper(patience=2, min_delta=0.05, mode="absolute")
    assert stopper.early_stop(1.0) is False
    assert stopper.early_stop(0.98) is False  # < 0.05 improvement -> counter = 1
    assert stopper.early_stop(0.97) is True  # counter = 2 -> stop


def test_fit_predict_variable_length_mlp_and_save_load(tmp_path: Path) -> None:
    train_batch = generate_synthetic_rankings(
        num_samples=160, num_items=(5, 11), num_features=6, seed=10
    )
    val_batch = generate_synthetic_rankings(
        num_samples=40, num_items=(5, 11), num_features=6, seed=11
    )

    scorer = MLPScorer(input_dim=6, hidden_dims=(32, 16), dropout=0.0)
    model = PlackettLuceModel(
        score_model=scorer,
        early_stopper=EarlyStopper(patience=15, min_delta=1e-4),
    )

    history = model.fit(
        train_batch,
        val_data=val_batch,
        lr=1e-2,
        epochs=60,
        batch_size=32,
        top_k=4,
        seed=42,
    )
    assert len(history.train_losses) >= 1
    assert len(history.val_losses) == len(history.train_losses)
    assert history.train_losses[-1] < history.train_losses[0]

    # Predictions must exclude padded items for every variable-length list
    preds = model.predict(val_batch)
    valid_counts = val_batch.item_mask.sum(dim=1).tolist()
    for row_pred, expected_len in zip(preds, valid_counts, strict=True):
        assert len(row_pred) == expected_len
        assert set(row_pred) == set(range(expected_len))

    top3_preds = model.predict(val_batch, top_k=3)
    assert all(len(p) == 3 for p in top3_preds)

    win_p = model.predict_win_probs(val_batch)
    assert torch.allclose(win_p.sum(dim=1), torch.ones(40), atol=1e-5)

    # Save and reload into a fresh model instance
    ckpt_path = tmp_path / "pl_model.pt"
    model.save(ckpt_path)

    reloaded = PlackettLuceModel(
        score_model=MLPScorer(input_dim=6, hidden_dims=(32, 16), dropout=0.0)
    ).load(ckpt_path)

    scores_orig = model.predict_scores(val_batch)
    scores_reloaded = reloaded.predict_scores(val_batch)
    valid = val_batch.item_mask
    assert torch.allclose(scores_orig[valid], scores_reloaded[valid], atol=1e-6)


def test_custom_nn_module_and_set_context_scorer() -> None:
    batch = generate_synthetic_rankings(num_samples=48, num_items=(4, 8), num_features=5, seed=21)

    # 1. Default LinearScorer via input_dim
    linear_model = PlackettLuceModel(input_dim=5)
    h_lin = linear_model.fit(batch, epochs=25, lr=2e-2)
    assert h_lin.train_losses[-1] < h_lin.train_losses[0]

    # 2. Custom user nn.Module with BatchNorm1d
    custom_model = PlackettLuceModel(score_model=_CustomBatchNormScorer(input_dim=5))
    h_cust = custom_model.fit(batch, epochs=20, batch_size=16, lr=1e-2, seed=1)
    assert h_cust.train_losses[-1] < h_cust.train_losses[0]

    # 3. Permutation-equivariant SetContextScorer (accepts item_mask)
    context_model = PlackettLuceModel(
        score_model=SetContextScorer(
            input_dim=5, d_model=16, num_heads=4, num_layers=1, dropout=0.0
        )
    )
    h_ctx = context_model.fit(batch, epochs=20, lr=1e-2)
    assert h_ctx.train_losses[-1] < h_ctx.train_losses[0]
    p_ord = context_model.predict_ordered_prob(batch, [0, 1])
    assert p_ord.shape == (48,)
    assert torch.all((p_ord >= 0.0) & (p_ord <= 1.0))


def test_itemwise_batchnorm_scorer_is_invariant_to_padding() -> None:
    torch.manual_seed(0)
    model_a = PlackettLuceModel(score_model=_CustomBatchNormScorer(input_dim=4))
    model_b = PlackettLuceModel(score_model=_CustomBatchNormScorer(input_dim=4))
    model_b.load_state_dict(model_a.state_dict())

    model_a.train()
    model_b.train()

    x_unpadded = torch.randn(3, 4, 4)
    m_unpadded = torch.ones(3, 4, dtype=torch.bool)
    x_padded = torch.cat([x_unpadded, torch.zeros(3, 8, 4)], dim=1)
    m_padded = torch.cat([m_unpadded, torch.zeros(3, 8, dtype=torch.bool)], dim=1)

    scores_a = model_a(x_unpadded, item_mask=m_unpadded)
    scores_b = model_b(x_padded, item_mask=m_padded)

    assert torch.allclose(scores_a, scores_b[:, :4], atol=1e-6)
    assert torch.all(torch.isneginf(scores_b[:, 4:]))


def test_regularization_validation() -> None:
    model = PlackettLuceModel(input_dim=3)
    batch = generate_synthetic_rankings(num_samples=8, num_items=4, num_features=3, seed=0)

    for bad in (-1e-4, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite and non-negative"):
            model.regularization_penalty(l1_lambda=bad)
        with pytest.raises(ValueError, match="finite and non-negative"):
            model.regularization_penalty(l2_lambda=bad)
        with pytest.raises(ValueError, match="finite and non-negative"):
            model.compute_loss(batch.features, batch.rankings, l1_lambda=bad)
        with pytest.raises(ValueError, match="finite and non-negative"):
            model.fit(batch, epochs=1, l2_lambda=bad)


def test_regularization_penalty_values_and_gradients() -> None:
    scorer = LinearScorer(input_dim=2, bias=True)
    with torch.no_grad():
        scorer.linear.weight.copy_(torch.tensor([[2.0, -3.0]]))
        scorer.linear.bias.copy_(torch.tensor([10.0]))
    model = PlackettLuceModel(score_model=scorer)

    # Defaults are zero
    assert float(model.regularization_penalty().item()) == 0.0

    # L1 only, L2 only (with 0.5 factor), and combined — bias excluded by default
    l1_pen = model.regularization_penalty(l1_lambda=0.2)
    assert torch.isclose(l1_pen, torch.tensor(0.2 * (2.0 + 3.0)))

    l2_pen = model.regularization_penalty(l2_lambda=0.4)
    assert torch.isclose(l2_pen, torch.tensor(0.5 * 0.4 * (4.0 + 9.0)))
    l2_pen.backward()
    assert scorer.linear.weight.grad is not None
    assert torch.allclose(scorer.linear.weight.grad, torch.tensor([[0.8, -1.2]]))
    assert scorer.linear.bias.grad is None

    scorer.zero_grad()
    both_pen = model.regularization_penalty(l1_lambda=0.2, l2_lambda=0.4, regularize_bias=True)
    expected = 0.2 * (2.0 + 3.0 + 10.0) + 0.5 * 0.4 * (4.0 + 9.0 + 100.0)
    assert torch.isclose(both_pen, torch.tensor(expected))


def test_regularization_excludes_norm_frozen_and_handles_empty() -> None:
    class _NormAndVectorScorer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale = nn.Parameter(torch.tensor([3.0, -4.0]))  # 1D non-bias, non-norm weight
            self.norm = nn.LayerNorm(2)
            self.bn = nn.BatchNorm1d(2)
            self.frozen = nn.Parameter(torch.tensor([100.0]), requires_grad=False)

        def forward(self, x: Tensor) -> Tensor:
            out: Tensor = (self.bn(self.norm(x)) * self.scale).sum(dim=-1) + self.frozen * 0.0
            return out

    model = PlackettLuceModel(score_model=_NormAndVectorScorer())
    # Default: only self.scale is penalized (norm/bn affine params and frozen param excluded)
    pen_excl = model.regularization_penalty(l2_lambda=2.0, regularize_bias=False)
    assert torch.isclose(pen_excl, torch.tensor(9.0 + 16.0))

    # Including biases/norms adds norm.weight (1,1), bn.weight (1,1); frozen still excluded
    pen_incl = model.regularization_penalty(l2_lambda=2.0, regularize_bias=True)
    assert torch.isclose(pen_incl, torch.tensor(9.0 + 16.0 + 2.0 + 2.0))

    # Parameterless scorer returns scalar 0 without error
    class _SumScorer(nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            return x.sum(dim=-1)

    empty_model = PlackettLuceModel(score_model=_SumScorer())
    assert float(empty_model.regularization_penalty(l1_lambda=1.0, l2_lambda=1.0).item()) == 0.0

    # SetContextScorer excludes Transformer attention biases (e.g. in_proj_bias) by default
    ctx_model = PlackettLuceModel(
        score_model=SetContextScorer(input_dim=4, d_model=8, num_heads=2, num_layers=1)
    )
    reg_param_ids = {id(p) for p in ctx_model._regularized_parameters(regularize_bias=False)}
    for name, param in ctx_model.named_parameters():
        if "bias" in name or "norm" in name:
            assert id(param) not in reg_param_ids


def test_fit_regularization_logging_and_shrinkage() -> None:
    train_batch = generate_synthetic_rankings(num_samples=80, num_items=6, num_features=5, seed=7)
    val_batch = generate_synthetic_rankings(num_samples=30, num_items=6, num_features=5, seed=8)

    # Verify val_losses is unpenalized NLL while train_losses includes the penalty
    model_check = PlackettLuceModel(input_dim=5)
    hist = model_check.fit(
        train_batch,
        val_data=val_batch,
        lr=1e-2,
        l1_lambda=0.5,
        l2_lambda=0.5,
        epochs=1,
        restore_best_weights=False,
    )
    with torch.no_grad():
        val_nll = float(
            model_check.compute_loss(
                val_batch.features, val_batch.rankings, item_mask=val_batch.item_mask
            ).item()
        )
        train_nll = float(
            model_check.compute_loss(
                train_batch.features, train_batch.rankings, item_mask=train_batch.item_mask
            ).item()
        )
    assert abs(hist.val_losses[0] - val_nll) < 1e-6
    assert hist.train_losses[0] > train_nll

    # Compare L2 norm: strong L2 shrinks weights vs unregularized
    m_base = PlackettLuceModel(input_dim=5)
    m_l2 = PlackettLuceModel(input_dim=5)
    m_l1 = PlackettLuceModel(input_dim=5)
    m_l2.load_state_dict(m_base.state_dict())
    m_l1.load_state_dict(m_base.state_dict())

    m_base.fit(train_batch, lr=5e-2, epochs=120)
    m_l2.fit(train_batch, lr=5e-2, l2_lambda=0.5, epochs=120)
    m_l1.fit(train_batch, lr=5e-2, l1_lambda=0.2, epochs=120)

    assert isinstance(m_base.score_model, LinearScorer)
    assert isinstance(m_l2.score_model, LinearScorer)
    assert isinstance(m_l1.score_model, LinearScorer)

    w_base = m_base.score_model.linear.weight.detach()
    w_l2 = m_l2.score_model.linear.weight.detach()
    w_l1 = m_l1.score_model.linear.weight.detach()

    assert float(w_l2.norm().item()) < float(w_base.norm().item())
    assert float(w_l1.abs().sum().item()) < float(w_base.abs().sum().item())
