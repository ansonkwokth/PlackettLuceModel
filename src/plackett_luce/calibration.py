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
        """Fit ``temperature_`` by minimizing validation Plackett-Luce NLL.

        Because ``NLL(beta * scores)`` is convex in inverse temperature
        ``beta = 1 / tau > 0``, its derivative ``f'(beta)`` is monotonically
        non-decreasing. We solve ``f'(exp(u)) = 0`` over
        ``u = log(beta) in [-log(max_temperature), -log(min_temperature)]`` using
        safeguarded secant/bisection, guaranteeing the global minimum on
        ``[min_temperature, max_temperature]`` without flat-clamp gradient traps.
        """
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
        # so autograd never computes 0 * (-inf) = NaN when differentiating beta * scores.
        scores_clean = torch.where(mask_bool, scores_detached, torch.zeros_like(scores_detached))

        def grad_wrt_beta(log_beta: float) -> float:
            beta = torch.tensor(
                math.exp(log_beta),
                dtype=torch.float64,
                device=scores_detached.device,
                requires_grad=True,
            )
            loss = plackett_luce_nll(
                scores_clean * beta,
                rankings_detached,
                item_mask=mask_bool,
                top_k=top_k,
                reduction="mean",
            )
            loss.backward()
            assert beta.grad is not None
            return float(beta.grad.item())

        u_lo = -math.log(self.max_temperature)
        u_hi = -math.log(self.min_temperature)
        g_lo = grad_wrt_beta(u_lo)
        g_hi = grad_wrt_beta(u_hi)

        if g_lo == 0.0 and g_hi == 0.0:
            # Degenerate case (e.g. constant scores or no active stages): keep init temperature.
            self.is_fitted_ = True
            return self
        if g_lo >= 0.0:
            self.temperature_ = self.max_temperature
            self.is_fitted_ = True
            return self
        if g_hi <= 0.0:
            self.temperature_ = self.min_temperature
            self.is_fitted_ = True
            return self

        tol = 1e-11
        u_best = 0.5 * (u_lo + u_hi)
        for _ in range(max_iter):
            span = u_hi - u_lo
            if span <= tol:
                u_best = 0.5 * (u_lo + u_hi)
                break
            # Safeguarded secant step inside the interior 80% of the bracket; fallback to bisection.
            denom = g_hi - g_lo
            if denom > 0.0:
                u_cand = u_lo - g_lo * span / denom
                if u_lo + 0.1 * span < u_cand < u_hi - 0.1 * span:
                    u_mid = u_cand
                else:
                    u_mid = 0.5 * (u_lo + u_hi)
            else:
                u_mid = 0.5 * (u_lo + u_hi)

            g_mid = grad_wrt_beta(u_mid)
            u_best = u_mid
            if abs(g_mid) <= tol:
                break
            if g_mid < 0.0:
                u_lo, g_lo = u_mid, g_mid
            else:
                u_hi, g_hi = u_mid, g_mid

        self.temperature_ = min(
            max(math.exp(-u_best), self.min_temperature),
            self.max_temperature,
        )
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
