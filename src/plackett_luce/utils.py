"""Training utilities such as early stopping."""

from __future__ import annotations

import math
from typing import Literal


class EarlyStopper:
    """Monitor scalar loss and signal early stopping when improvement stalls."""

    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 1e-4,
        mode: Literal["absolute", "relative"] = "absolute",
    ) -> None:
        if patience <= 0:
            raise ValueError("patience must be a positive integer.")
        if min_delta < 0.0:
            raise ValueError("min_delta must be non-negative.")
        if mode not in ("absolute", "relative"):
            raise ValueError(f"mode must be 'absolute' or 'relative', got {mode!r}")

        self.patience = patience
        self.min_delta = min_delta
        self.mode: Literal["absolute", "relative"] = mode
        self.counter: int = 0
        self.best_loss: float = math.inf

    def reset(self) -> None:
        """Reset internal counter and best loss."""
        self.counter = 0
        self.best_loss = math.inf

    def step(self, current_loss: float) -> tuple[bool, bool]:
        """Record ``current_loss`` and return ``(should_stop, is_new_best)``."""
        if not math.isfinite(current_loss):
            self.counter += 1
            return self.counter >= self.patience, False

        if math.isinf(self.best_loss):
            self.best_loss = current_loss
            self.counter = 0
            return False, True

        if self.mode == "relative":
            threshold = self.best_loss - abs(self.best_loss) * self.min_delta
        else:
            threshold = self.best_loss - self.min_delta

        if current_loss < threshold:
            self.best_loss = current_loss
            self.counter = 0
            return False, True

        self.counter += 1
        return self.counter >= self.patience, False

    def early_stop(self, current_loss: float) -> bool:
        """Return ``True`` when training should halt."""
        should_stop, _ = self.step(current_loss)
        return should_stop
