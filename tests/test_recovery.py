"""Simulation tests: does ``fit`` recover known ground-truth Plackett-Luce parameters?"""

from __future__ import annotations

import torch

from plackett_luce.backbones import LinearScorer, MLPScorer
from plackett_luce.data import RankedBatch, pad_ranking_groups
from plackett_luce.functional import sample_rankings
from plackett_luce.model import PlackettLuceModel

TRUE_BETA = torch.tensor([1.5, -1.0, 0.7, 0.0, -0.4, 0.9], dtype=torch.float32)


def _simulate(num_lists: int, seed: int, min_items: int = 6, max_items: int = 12) -> RankedBatch:
    """Draw variable-length lists whose rankings follow PL with utilities ``X @ TRUE_BETA``."""
    gen = torch.Generator().manual_seed(seed)
    features: list[torch.Tensor] = []
    rankings: list[torch.Tensor] = []
    for _ in range(num_lists):
        n = int(torch.randint(min_items, max_items + 1, (1,), generator=gen).item())
        x = torch.randn((n, TRUE_BETA.numel()), generator=gen)
        ranking = sample_rankings(x @ TRUE_BETA, n_samples=1, generator=gen).squeeze(0)
        features.append(x)
        rankings.append(ranking)
    return pad_ranking_groups(features, rankings)


def _kendall_tau(a: torch.Tensor, b: torch.Tensor) -> float:
    n = a.numel()
    conc = 0
    for i in range(n):
        for j in range(i + 1, n):
            conc += int(torch.sign(a[i] - a[j]) * torch.sign(b[i] - b[j]))
    return conc / (n * (n - 1) / 2)


def _fitted_beta(model: PlackettLuceModel) -> torch.Tensor:
    scorer = model.score_model
    assert isinstance(scorer, LinearScorer)
    return scorer.linear.weight.detach().squeeze(0)


def test_linear_model_recovers_true_coefficients_full_ranking() -> None:
    batch = _simulate(num_lists=1500, seed=0)
    model = PlackettLuceModel(input_dim=TRUE_BETA.numel())
    model.fit(batch, lr=0.05, epochs=300, seed=0)

    beta_hat = _fitted_beta(model)
    cosine = torch.nn.functional.cosine_similarity(beta_hat, TRUE_BETA, dim=0)
    # PL utilities are identified up to additive constants only; the scale IS identified.
    assert cosine > 0.99
    assert torch.allclose(beta_hat, TRUE_BETA, atol=0.15)


def test_linear_model_recovers_coefficients_from_top4_only() -> None:
    """Training on only the top-4 finishers (as in racing) should still recover beta."""
    batch = _simulate(num_lists=3000, seed=1)
    model = PlackettLuceModel(input_dim=TRUE_BETA.numel())
    model.fit(batch, lr=0.05, epochs=300, top_k=4, seed=1)

    beta_hat = _fitted_beta(model)
    cosine = torch.nn.functional.cosine_similarity(beta_hat, TRUE_BETA, dim=0)
    assert cosine > 0.98
    assert torch.allclose(beta_hat, TRUE_BETA, atol=0.25)


def test_estimation_error_shrinks_with_more_data() -> None:
    errors: list[float] = []
    for n_lists in (150, 2000):
        batch = _simulate(num_lists=n_lists, seed=2)
        model = PlackettLuceModel(input_dim=TRUE_BETA.numel())
        model.fit(batch, lr=0.05, epochs=300, seed=2)
        errors.append(float((_fitted_beta(model) - TRUE_BETA).norm()))
    assert errors[1] < errors[0]


def test_mlp_recovers_held_out_ordering() -> None:
    """A flexible MLP should rank unseen lists consistently with the true utilities."""
    train = _simulate(num_lists=1500, seed=3)
    test = _simulate(num_lists=40, seed=4, min_items=8, max_items=8)
    model = PlackettLuceModel(
        score_model=MLPScorer(input_dim=TRUE_BETA.numel(), hidden_dims=(32, 16), dropout=0.0)
    )
    model.fit(train, lr=0.01, epochs=150, batch_size=128, seed=3)

    scores = model.predict_scores(test)
    true_scores = test.features @ TRUE_BETA
    taus = [_kendall_tau(scores[i], true_scores[i]) for i in range(scores.shape[0])]
    assert sum(taus) / len(taus) > 0.8
