"""Unit tests for Plackett-Luce temperature calibration."""

from __future__ import annotations

import torch

from plackett_luce.calibration import TemperatureScaler
from plackett_luce.functional import plackett_luce_nll, sample_rankings


def test_temperature_scaler_recovers_true_scale_and_reduces_nll() -> None:
    gen = torch.Generator().manual_seed(99)
    true_logits = torch.randn((600, 8), generator=gen, dtype=torch.float64)
    rankings = sample_rankings(true_logits, n_samples=1, generator=gen).squeeze(1)

    # Simulate an overconfident uncalibrated scorer (e.g. raw GBDT scores scaled by 3.5x)
    true_tau = 3.5
    uncalibrated_scores = true_logits * true_tau

    nll_before = float(plackett_luce_nll(uncalibrated_scores, rankings, top_k=4).item())
    scaler = TemperatureScaler().fit(uncalibrated_scores, rankings, top_k=4)
    calibrated = scaler.transform(uncalibrated_scores)
    nll_after = float(plackett_luce_nll(calibrated, rankings, top_k=4).item())

    assert scaler.is_fitted_
    assert 2.8 < scaler.temperature_ < 4.2
    assert nll_after < nll_before - 0.5

    restored = TemperatureScaler().load_state_dict(scaler.state_dict())
    assert restored.temperature_ == scaler.temperature_
    assert restored.is_fitted_ is True


def test_temperature_scaler_handles_minus_inf_padded_scores() -> None:
    gen = torch.Generator().manual_seed(123)
    logits = torch.randn((120, 6), generator=gen, dtype=torch.float32) * 2.5
    mask = torch.tensor(
        [[True, True, True, True, False, False]] * 60 + [[True, True, True, True, True, True]] * 60
    )
    masked_logits = logits.masked_fill(~mask, -torch.inf)
    rankings = sample_rankings(logits / 2.5, n_samples=1, item_mask=mask, generator=gen).squeeze(1)

    scaler = TemperatureScaler().fit(masked_logits, rankings, item_mask=mask, top_k=3)
    assert torch.isfinite(torch.tensor(scaler.temperature_))
    assert 1.5 < scaler.temperature_ < 4.0
    calibrated = scaler.transform(masked_logits)
    assert torch.all(torch.isneginf(calibrated[~mask]))
    assert torch.all(torch.isfinite(calibrated[mask]))


def test_temperature_scaler_boundary_and_extreme_scales() -> None:
    gen = torch.Generator().manual_seed(7)
    true_logits = torch.randn((300, 6), generator=gen, dtype=torch.float64)
    rankings = sample_rankings(true_logits, n_samples=1, generator=gen).squeeze(1)

    # Very small optimal temperature (underconfident scores)
    underconfident = true_logits * 0.05
    scaler_small = TemperatureScaler(min_temperature=1e-3, max_temperature=1e3).fit(
        underconfident, rankings
    )
    assert 0.03 < scaler_small.temperature_ < 0.08

    # Anti-correlated scores: optimal beta -> 0+, so temperature hits max_temperature
    anticorrelated = -true_logits
    scaler_max = TemperatureScaler(min_temperature=1e-3, max_temperature=50.0).fit(
        anticorrelated, rankings
    )
    assert scaler_max.temperature_ == 50.0
