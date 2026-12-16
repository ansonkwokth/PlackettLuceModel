"""Simulation tests: does ``fit`` recover known ground-truth Plackett-Luce parameters?"""

from __future__ import annotations

from collections.abc import Callable

import torch

from plackett_luce.backbones import LinearScorer, MLPScorer
from plackett_luce.calibration import TemperatureScaler
from plackett_luce.data import RankedBatch, pad_ranking_groups
from plackett_luce.functional import plackett_luce_nll, sample_rankings
from plackett_luce.model import PlackettLuceModel
from plackett_luce.utils import EarlyStopper

TRUE_BETA = torch.tensor([1.5, -1.0, 0.7, 0.0, -0.4, 0.9], dtype=torch.float32)


def _linear_utility(x: torch.Tensor) -> torch.Tensor:
    return x @ TRUE_BETA


def _nonlinear_utility(x: torch.Tensor) -> torch.Tensor:
    """Ground truth with interaction, quadratic, and sinusoidal terms (not linear in x)."""
    return (
        1.2 * torch.sin(2.0 * x[:, 0])
        + 1.0 * x[:, 1] * x[:, 2]
        + 0.6 * x[:, 3] ** 2
        - 0.8 * x[:, 4]
    )


def _simulate(
    num_lists: int,
    seed: int,
    min_items: int = 6,
    max_items: int = 12,
    utility: Callable[[torch.Tensor], torch.Tensor] = _linear_utility,
) -> RankedBatch:
    """Draw variable-length lists whose rankings follow PL with the given true utility."""
    gen = torch.Generator().manual_seed(seed)
    features: list[torch.Tensor] = []
    rankings: list[torch.Tensor] = []
    for _ in range(num_lists):
        n = int(torch.randint(min_items, max_items + 1, (1,), generator=gen).item())
        x = torch.randn((n, TRUE_BETA.numel()), generator=gen)
        ranking = sample_rankings(utility(x), n_samples=1, generator=gen).squeeze(0)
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


def _heldout_nll(scores: torch.Tensor, batch: RankedBatch) -> float:
    return float(plackett_luce_nll(scores, batch.rankings, item_mask=batch.item_mask).item())


def test_mlp_recovers_nonlinear_truth_and_beats_linear() -> None:
    """With a nonlinear true utility, an MLP must approach the oracle and beat a linear model."""
    train = _simulate(num_lists=3000, seed=5, utility=_nonlinear_utility)
    test = _simulate(num_lists=300, seed=6, utility=_nonlinear_utility)

    mlp = PlackettLuceModel(
        score_model=MLPScorer(input_dim=TRUE_BETA.numel(), hidden_dims=(64, 32), dropout=0.0)
    )
    mlp.fit(train, lr=0.01, epochs=200, batch_size=256, seed=5)

    linear = PlackettLuceModel(input_dim=TRUE_BETA.numel())
    linear.fit(train, lr=0.05, epochs=200, seed=5)

    true_scores = torch.zeros(test.features.shape[:2])
    for i in range(test.features.shape[0]):
        n = int(test.item_mask[i].sum().item())
        true_scores[i, :n] = _nonlinear_utility(test.features[i, :n])
    true_scores = true_scores.masked_fill(~test.item_mask, -torch.inf)

    mlp_scores = mlp.predict_scores(test)
    nll_oracle = _heldout_nll(true_scores, test)
    nll_mlp = _heldout_nll(mlp_scores, test)
    nll_linear = _heldout_nll(linear.predict_scores(test), test)
    print(f"held-out NLL oracle={nll_oracle:.3f} mlp={nll_mlp:.3f} linear={nll_linear:.3f}")

    # The MLP is much closer to the oracle (true generating utilities) than the linear model.
    assert nll_mlp < nll_linear - 0.3
    assert nll_mlp - nll_oracle < 0.5 * (nll_linear - nll_oracle)

    taus = []
    for i in range(test.features.shape[0]):
        n = int(test.item_mask[i].sum().item())
        taus.append(_kendall_tau(mlp_scores[i, :n], true_scores[i, :n]))
    assert sum(taus) / len(taus) > 0.7


def _true_batch_scores(
    batch: RankedBatch,
    utility: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    out = torch.full(batch.features.shape[:2], -torch.inf, dtype=torch.float32)
    for i in range(batch.features.shape[0]):
        n = int(batch.item_mask[i].sum().item())
        out[i, :n] = utility(batch.features[i, :n])
    return out


def _group_center_valid_scores(scores: torch.Tensor, item_mask: torch.Tensor) -> torch.Tensor:
    """Return 1D vector of within-group mean-centered scores over all valid items."""
    centered_chunks: list[torch.Tensor] = []
    for i in range(scores.shape[0]):
        valid_s = scores[i][item_mask[i]].to(dtype=torch.float64)
        centered_chunks.append(valid_s - valid_s.mean())
    return torch.cat(centered_chunks, dim=0)


def test_four_way_split_linear_recovery_and_calibration() -> None:
    """4-way split (train/val/cal/test): L2-shrunk linear model calibrated via TemperatureScaler."""
    train = _simulate(num_lists=2500, seed=101)
    val = _simulate(num_lists=400, seed=102)
    cal = _simulate(num_lists=1000, seed=103)
    test = _simulate(num_lists=600, seed=104)

    torch.manual_seed(101)
    model = PlackettLuceModel(
        input_dim=TRUE_BETA.numel(),
        early_stopper=EarlyStopper(patience=20, min_delta=1e-4),
    )
    # L2 weight decay with minibatches shrinks w_hat below w* (underconfident logits).
    model.fit(
        train,
        val_data=val,
        lr=0.005,
        weight_decay=1.2,
        epochs=200,
        batch_size=64,
        top_k=3,
        seed=101,
    )

    w_raw = _fitted_beta(model)
    cal_raw_scores = model.predict_scores(cal)
    scaler = TemperatureScaler().fit(
        cal_raw_scores, cal.rankings, item_mask=cal.item_mask, top_k=3
    )
    tau_hat = scaler.temperature_
    assert tau_hat < 1.0, f"Expected shrunk linear logits to have tau < 1.0, got {tau_hat:.4f}"

    w_cal = w_raw / float(tau_hat)
    cosine = float(torch.nn.functional.cosine_similarity(w_cal, TRUE_BETA, dim=0).item())
    raw_rel_l2 = float((w_raw - TRUE_BETA).norm().item() / TRUE_BETA.norm().item())
    cal_rel_l2 = float((w_cal - TRUE_BETA).norm().item() / TRUE_BETA.norm().item())
    assert cosine > 0.995
    assert cal_rel_l2 < 0.5 * raw_rel_l2

    test_raw_scores = model.predict_scores(test)
    test_cal_scores = scaler.transform(test_raw_scores)
    oracle_test_scores = _true_batch_scores(test, _linear_utility)

    nll_raw = float(
        plackett_luce_nll(test_raw_scores, test.rankings, item_mask=test.item_mask, top_k=3).item()
    )
    nll_cal = float(
        plackett_luce_nll(test_cal_scores, test.rankings, item_mask=test.item_mask, top_k=3).item()
    )
    nll_oracle = float(
        plackett_luce_nll(
            oracle_test_scores, test.rankings, item_mask=test.item_mask, top_k=3
        ).item()
    )

    assert nll_cal < nll_raw
    assert (nll_cal - nll_oracle) < 0.05


def test_four_way_split_nonlinear_mlp_recovery_and_calibration() -> None:
    """4-way split with variable group sizes and nonlinear truth: centered slope -> ~1.0."""
    train = _simulate(
        num_lists=3500, seed=201, min_items=6, max_items=12, utility=_nonlinear_utility
    )
    val = _simulate(num_lists=500, seed=202, min_items=6, max_items=12, utility=_nonlinear_utility)
    cal = _simulate(num_lists=1000, seed=203, min_items=6, max_items=12, utility=_nonlinear_utility)
    test = _simulate(num_lists=600, seed=204, min_items=6, max_items=12, utility=_nonlinear_utility)

    torch.manual_seed(201)
    model = PlackettLuceModel(
        score_model=MLPScorer(
            input_dim=TRUE_BETA.numel(),
            hidden_dims=(64, 32),
            dropout=0.0,
            layer_norm=False,
        ),
        early_stopper=EarlyStopper(patience=18, min_delta=1e-4),
    )
    model.fit(
        train,
        val_data=val,
        lr=0.005,
        weight_decay=0.6,
        epochs=180,
        batch_size=128,
        top_k=3,
        seed=201,
    )

    cal_scores = model.predict_scores(cal)
    scaler = TemperatureScaler().fit(cal_scores, cal.rankings, item_mask=cal.item_mask, top_k=3)

    raw_test = model.predict_scores(test)
    cal_test = scaler.transform(raw_test)
    oracle_test = _true_batch_scores(test, _nonlinear_utility)

    true_centered = _group_center_valid_scores(oracle_test, test.item_mask)
    raw_centered = _group_center_valid_scores(raw_test, test.item_mask)
    cal_centered = _group_center_valid_scores(cal_test, test.item_mask)

    corr = float(torch.corrcoef(torch.stack([true_centered, cal_centered]))[0, 1].item())
    denom = float((true_centered * true_centered).sum().item())
    raw_slope = float((true_centered * raw_centered).sum().item()) / denom
    cal_slope = float((true_centered * cal_centered).sum().item()) / denom

    assert corr > 0.85
    assert abs(cal_slope - 1.0) < abs(raw_slope - 1.0)
    assert 0.80 <= cal_slope <= 1.20

    nll_raw = float(
        plackett_luce_nll(raw_test, test.rankings, item_mask=test.item_mask, top_k=3).item()
    )
    nll_cal = float(
        plackett_luce_nll(cal_test, test.rankings, item_mask=test.item_mask, top_k=3).item()
    )
    nll_oracle = float(
        plackett_luce_nll(oracle_test, test.rankings, item_mask=test.item_mask, top_k=3).item()
    )
    assert nll_cal < nll_raw
    assert (nll_cal - nll_oracle) < 0.35


def test_four_way_split_overconfident_mlp_calibration() -> None:
    """Over-parameterized unregularized MLP on a small split is overconfident (tau_hat > 1)."""
    train = _simulate(
        num_lists=180, seed=301, min_items=6, max_items=10, utility=_nonlinear_utility
    )
    cal = _simulate(num_lists=800, seed=302, min_items=6, max_items=10, utility=_nonlinear_utility)
    test = _simulate(num_lists=600, seed=303, min_items=6, max_items=10, utility=_nonlinear_utility)

    torch.manual_seed(301)
    overfit_model = PlackettLuceModel(
        score_model=MLPScorer(
            input_dim=TRUE_BETA.numel(),
            hidden_dims=(128, 64),
            dropout=0.0,
            layer_norm=False,
        )
    )
    overfit_model.fit(
        train,
        lr=0.01,
        weight_decay=0.0,
        epochs=250,
        batch_size=64,
        top_k=3,
        restore_best_weights=False,
        seed=301,
    )

    cal_scores = overfit_model.predict_scores(cal)
    scaler = TemperatureScaler().fit(cal_scores, cal.rankings, item_mask=cal.item_mask, top_k=3)
    assert scaler.temperature_ > 1.0, f"Expected tau > 1.0, got {scaler.temperature_:.4f}"

    raw_test = overfit_model.predict_scores(test)
    cal_test = scaler.transform(raw_test)
    nll_raw = float(
        plackett_luce_nll(raw_test, test.rankings, item_mask=test.item_mask, top_k=3).item()
    )
    nll_cal = float(
        plackett_luce_nll(cal_test, test.rankings, item_mask=test.item_mask, top_k=3).item()
    )
    assert nll_cal < nll_raw
