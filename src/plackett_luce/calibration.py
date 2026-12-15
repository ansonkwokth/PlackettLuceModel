"""Post-hoc temperature scaling for Plackett-Luce ranking scores."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from plackett_luce.functional import normalize_item_mask, plackett_luce_nll


class TemperatureScaler:
    """Calibrate arbitrary 1D ranking scores ``s`` into Plackett-Luce logits ``s / tau``.

    Works on raw scores from any ranking model (PyTorch neural networks, gradient-boosted
    trees such as LightGBM/XGBoost, Elo ratings, or linear rankers). Fit strictly on a
    held-out validation split to avoid overfitting the temperature parameter.
    """

    def __init__(
        self,
        init_temperature: float = 1.0,
        min_temperature: float = 1e-3,
        max_temperature: float = 1e3,
    ) -> None:
        if init_temperature <= 0:
            raise ValueError("init_temperature must be positive")
        if min_temperature <= 0 or min_temperature >= max_temperature:
            raise ValueError("Expected 0 < min_temperature < max_temperature")

        self.min_temperature: float = float(min_temperature)
        self.max_temperature: float = float(max_temperature)
        self.temperature_: float = float(
            min(max(init_temperature, self.min_temperature), self.max_temperature)
        )
        self.is_fitted_: bool = False

    def fit(
        self,
        scores: Tensor,
        rankings: Tensor,
        item_mask: Tensor | None = None,
        top_k: int | None = None,
        max_iter: int = 100,
        lr: float = 0.25,
    ) -> TemperatureScaler:
        """Fit ``temperature_`` by minimizing validation Plackett-Luce NLL via L-BFGS."""
        if max_iter <= 0:
            raise ValueError("max_iter must be positive")
        if lr <= 0:
            raise ValueError("lr must be positive")

        scores_detached = scores.detach().to(dtype=torch.float64)
        rankings_detached = rankings.detach()
        raw_mask = item_mask.detach() if item_mask is not None else None
        mask_bool = normalize_item_mask(scores_detached, raw_mask)
        if bool((~torch.isfinite(scores_detached[mask_bool])).any()):
            raise ValueError("Valid (unmasked) items in `scores` must have finite values.")
        # Zero out masked padding slots (which may carry -inf from predict_scores)
        # so autograd never computes 0 * (-inf) = NaN when differentiating scores / tau.
        scores_clean = torch.where(mask_bool, scores_detached, torch.zeros_like(scores_detached))

        min_log_t = math.log(self.min_temperature)
        max_log_t = math.log(self.max_temperature)
        log_temp = torch.tensor(
            math.log(self.temperature_),
            dtype=torch.float64,
            device=scores_detached.device,
            requires_grad=True,
        )

        optimizer = torch.optim.LBFGS(
            [log_temp],
            lr=lr,
            max_iter=max_iter,
            line_search_fn="strong_wolfe",
        )

        def closure() -> Tensor:
            optimizer.zero_grad()
            clamped_log_t = torch.clamp(log_temp, min=min_log_t, max=max_log_t)
            scaled_scores = scores_clean / torch.exp(clamped_log_t)
            loss = plackett_luce_nll(
                scaled_scores,
                rankings_detached,
                item_mask=mask_bool,
                top_k=top_k,
                reduction="mean",
            )
            loss.backward()
            return loss

        optimizer.step(closure)
        fitted_log_t = float(torch.clamp(log_temp.detach(), min=min_log_t, max=max_log_t).item())
        self.temperature_ = math.exp(fitted_log_t)
        self.is_fitted_ = True
        return self

    def transform(self, scores: Tensor) -> Tensor:
        """Scale ``scores`` by ``1 / temperature_``."""
        return scores / self.temperature_

    def state_dict(self) -> dict[str, float | bool]:
        """Return a JSON/checkpoint-friendly state dictionary."""
        return {
            "temperature": self.temperature_,
            "min_temperature": self.min_temperature,
            "max_temperature": self.max_temperature,
            "is_fitted": self.is_fitted_,
        }

    def load_state_dict(self, state: dict[str, float | bool]) -> TemperatureScaler:
        """Restore calibrated temperature parameters from ``state_dict()``."""
        self.min_temperature = float(state["min_temperature"])
        self.max_temperature = float(state["max_temperature"])
        self.temperature_ = float(state["temperature"])
        self.is_fitted_ = bool(state["is_fitted"])
        return self
