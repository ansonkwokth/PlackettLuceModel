"""PyTorch Plackett-Luce listwise ranking estimator."""

from __future__ import annotations

import copy
import inspect
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

from plackett_luce.backbones import LinearScorer
from plackett_luce.data import RankedBatch
from plackett_luce.functional import (
    marginal_rank_probs,
    normalize_item_mask,
    ordered_subset_prob,
    plackett_luce_nll,
    subset_in_top_k_prob,
    unordered_subset_prob,
    win_probs,
)
from plackett_luce.utils import EarlyStopper

ValidationData = RankedBatch | tuple[Tensor, Tensor] | tuple[Tensor, Tensor, Tensor | None]

_NORM_MODULE_TYPES: tuple[type[nn.Module], ...] = (
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.SyncBatchNorm,
    nn.InstanceNorm1d,
    nn.InstanceNorm2d,
    nn.InstanceNorm3d,
    nn.LayerNorm,
    nn.GroupNorm,
)


def _validate_reg_lambda(name: str, value: float) -> None:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and non-negative, got {value}")


@dataclass(frozen=True)
class TrainingHistory:
    """Summary of a ``PlackettLuceModel.fit`` run."""

    train_losses: tuple[float, ...]
    val_losses: tuple[float, ...]
    best_epoch: int
    best_loss: float
    stopped_early: bool


def _accepts_item_mask(module: nn.Module) -> bool:
    """Detect whether ``module.forward`` accepts an ``item_mask`` keyword argument."""
    try:
        sig = inspect.signature(module.forward)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.name == "item_mask":
            return True
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return False


def _unpack_inputs(
    data: Tensor | RankedBatch,
    rankings: Tensor | None,
    item_mask: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor | None]:
    if isinstance(data, RankedBatch):
        if data.rankings.numel() == 0:
            raise ValueError(
                "RankedBatch has empty rankings; cannot compute training/validation loss."
            )
        return data.features, data.rankings, data.item_mask
    if rankings is None:
        raise ValueError("rankings tensor is required when X is passed as a Tensor.")
    return data, rankings, item_mask


def _unpack_validation_data(val_data: ValidationData) -> tuple[Tensor, Tensor, Tensor | None]:
    if isinstance(val_data, RankedBatch):
        if val_data.rankings.numel() == 0:
            raise ValueError("Validation RankedBatch has empty rankings.")
        return val_data.features, val_data.rankings, val_data.item_mask
    if len(val_data) == 2:
        x_val, r_val = val_data
        return x_val, r_val, None
    if len(val_data) == 3:
        x_val, r_val, m_val = val_data
        return x_val, r_val, m_val
    raise ValueError("val_data must be a RankedBatch or a 2- or 3-tuple of tensors.")


class PlackettLuceModel(nn.Module):
    """Flexible PyTorch Plackett-Luce listwise ranking model.

    Accepts any custom ``torch.nn.Module`` ``score_model`` outputting 1D item scores
    (either item-wise ``(N, D) -> (N, 1) | (N,)`` or list-context
    ``(B, M, D), item_mask -> (B, M)``), or builds a ``LinearScorer`` when
    ``input_dim`` is supplied without ``score_model``.
    """

    def __init__(
        self,
        score_model: nn.Module | None = None,
        *,
        input_dim: int | None = None,
        early_stopper: EarlyStopper | None = None,
        listwise_scorer: bool | None = None,
    ) -> None:
        super().__init__()
        if score_model is None:
            if input_dim is None:
                raise ValueError("Provide either `score_model` or `input_dim`.")
            score_model = LinearScorer(input_dim=input_dim)

        self.score_model: nn.Module = score_model
        self.early_stopper: EarlyStopper | None = early_stopper
        self._is_listwise: bool = (
            listwise_scorer if listwise_scorer is not None else _accepts_item_mask(score_model)
        )

    def forward(self, X: Tensor, item_mask: Tensor | None = None) -> Tensor:
        """Compute Plackett-Luce item logits of shape ``(batch_size, max_items)``."""
        if X.ndim != 3:
            raise ValueError(
                "Expected 3D input X of shape (batch_size, max_items, input_dim), "
                f"got {tuple(X.shape)}"
            )
        batch_size, max_items, input_dim = X.shape

        if self._is_listwise:
            raw_scores: Tensor = self.score_model(X, item_mask=item_mask)
            if raw_scores.ndim == 3 and raw_scores.shape[-1] == 1:
                scores = raw_scores.squeeze(-1)
            elif raw_scores.shape == (batch_size, max_items):
                scores = raw_scores
            else:
                raise ValueError(
                    f"Listwise score_model must output shape ({batch_size}, {max_items}) "
                    f"or ({batch_size}, {max_items}, 1), got {tuple(raw_scores.shape)}"
                )
            if item_mask is not None:
                mask_bool = normalize_item_mask(scores, item_mask)
                scores = scores.masked_fill(~mask_bool, -torch.inf)
            return scores

        if item_mask is not None:
            mask_bool = item_mask.to(device=X.device, dtype=torch.bool)
            if mask_bool.shape != (batch_size, max_items):
                raise ValueError(
                    f"item_mask shape {tuple(mask_bool.shape)} "
                    f"must match scores shape {(batch_size, max_items)}"
                )
            num_valid = int(mask_bool.sum().item())
            if num_valid == 0:
                return torch.full(
                    (batch_size, max_items), -torch.inf, dtype=X.dtype, device=X.device
                )
            # Only pass valid items through item-wise scorers so padded zeros never
            # corrupt stateful layers like BatchNorm1d or waste compute.
            valid_x = X[mask_bool]
            raw_valid: Tensor = self.score_model(valid_x)
            if raw_valid.shape == (num_valid, 1) or raw_valid.shape == (num_valid,):
                flat_valid = raw_valid.reshape(num_valid)
            else:
                raise ValueError(
                    "Item-wise score_model must produce 1 scalar per item "
                    f"(expected ({num_valid}, 1) or ({num_valid},), "
                    f"got {tuple(raw_valid.shape)})."
                )
            scores = torch.full(
                (batch_size, max_items),
                -torch.inf,
                dtype=flat_valid.dtype,
                device=flat_valid.device,
            )
            return scores.masked_scatter(mask_bool, flat_valid)

        x_flat = X.reshape(batch_size * max_items, input_dim)
        raw_flat: Tensor = self.score_model(x_flat)
        if raw_flat.shape == (batch_size * max_items, 1) or raw_flat.shape == (
            batch_size * max_items,
        ):
            return raw_flat.reshape(batch_size, max_items)
        raise ValueError(
            "Item-wise score_model must produce 1 scalar per item "
            f"(expected ({batch_size * max_items}, 1) or ({batch_size * max_items},), "
            f"got {tuple(raw_flat.shape)})."
        )

    def _regularized_parameters(self, *, regularize_bias: bool) -> list[nn.Parameter]:
        """Return trainable parameters subject to explicit L1/L2 penalties."""
        if regularize_bias:
            return [p for p in self.parameters() if p.requires_grad]

        excluded_ids: set[int] = set()
        for module in self.modules():
            if isinstance(module, _NORM_MODULE_TYPES):
                for param in module.parameters(recurse=False):
                    excluded_ids.add(id(param))
            else:
                for name, param in module.named_parameters(recurse=False):
                    if name == "bias" or name.endswith("_bias") or name.startswith("bias_"):
                        excluded_ids.add(id(param))

        return [p for p in self.parameters() if p.requires_grad and id(p) not in excluded_ids]

    def regularization_penalty(
        self,
        *,
        l1_lambda: float = 0.0,
        l2_lambda: float = 0.0,
        regularize_bias: bool = False,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> Tensor:
        """Compute ``l1_lambda * sum(|w|) + 0.5 * l2_lambda * sum(w^2)``.

        Only parameters with ``requires_grad=True`` are included. When
        ``regularize_bias`` is ``False``, bias terms and affine parameters of
        normalization layers are excluded.
        """
        _validate_reg_lambda("l1_lambda", l1_lambda)
        _validate_reg_lambda("l2_lambda", l2_lambda)

        ref = next(self.parameters(), None)
        target_device = (
            torch.device(device)
            if device is not None
            else (ref.device if ref is not None else torch.device("cpu"))
        )
        target_dtype = (
            dtype
            if dtype is not None
            else (ref.dtype if ref is not None and ref.is_floating_point() else torch.float32)
        )
        penalty = torch.zeros((), device=target_device, dtype=target_dtype)
        if l1_lambda == 0.0 and l2_lambda == 0.0:
            return penalty

        params = self._regularized_parameters(regularize_bias=regularize_bias)
        if not params:
            return penalty

        if l1_lambda > 0.0:
            l1_term = torch.zeros_like(penalty)
            for param in params:
                l1_term = l1_term + param.abs().sum()
            penalty = penalty + l1_lambda * l1_term
        if l2_lambda > 0.0:
            l2_term = torch.zeros_like(penalty)
            for param in params:
                l2_term = l2_term + param.pow(2).sum()
            penalty = penalty + 0.5 * l2_lambda * l2_term
        return penalty

    def compute_loss(
        self,
        X: Tensor,
        rankings: Tensor,
        item_mask: Tensor | None = None,
        top_k: int | None = None,
        position_weights: Tensor | Sequence[float] | None = None,
        *,
        l1_lambda: float = 0.0,
        l2_lambda: float = 0.0,
        regularize_bias: bool = False,
    ) -> Tensor:
        """Forward pass + masked Plackett-Luce NLL (plus optional L1/L2 penalty)."""
        _validate_reg_lambda("l1_lambda", l1_lambda)
        _validate_reg_lambda("l2_lambda", l2_lambda)
        scores = self.forward(X, item_mask=item_mask)
        nll = plackett_luce_nll(
            scores=scores,
            rankings=rankings,
            item_mask=item_mask,
            top_k=top_k,
            position_weights=position_weights,
            reduction="mean",
        )
        if l1_lambda == 0.0 and l2_lambda == 0.0:
            return nll
        return nll + self.regularization_penalty(
            l1_lambda=l1_lambda,
            l2_lambda=l2_lambda,
            regularize_bias=regularize_bias,
            device=nll.device,
            dtype=nll.dtype,
        )

    def fit(
        self,
        X: Tensor | RankedBatch,
        rankings: Tensor | None = None,
        *,
        item_mask: Tensor | None = None,
        val_data: ValidationData | None = None,
        lr: float = 1e-2,
        weight_decay: float = 0.0,
        l1_lambda: float = 0.0,
        l2_lambda: float = 0.0,
        regularize_bias: bool = False,
        epochs: int = 200,
        batch_size: int | None = None,
        top_k: int | None = None,
        position_weights: Tensor | Sequence[float] | None = None,
        early_stopper: EarlyStopper | None = None,
        restore_best_weights: bool = True,
        grad_clip_norm: float | None = 5.0,
        device: str | torch.device | None = None,
        seed: int | None = None,
        verbose: bool = False,
    ) -> TrainingHistory:
        """Fit model parameters via Plackett-Luce maximum likelihood (AdamW).

        Optional explicit penalties ``l1_lambda * sum(|w|) + 0.5 * l2_lambda * sum(w^2)``
        are added to the mean batch NLL during training. Note that ``weight_decay``
        is AdamW's decoupled weight decay, so combining ``weight_decay > 0`` with
        ``l2_lambda > 0`` penalizes weights twice.

        ``TrainingHistory.train_losses`` records the total (regularized) training
        loss, while ``TrainingHistory.val_losses`` and validation-based early
        stopping always evaluate unpenalized NLL.
        """
        if epochs <= 0:
            raise ValueError(f"epochs must be positive, got {epochs}")
        if lr <= 0.0:
            raise ValueError(f"lr must be positive, got {lr}")
        if batch_size is not None and batch_size <= 0:
            raise ValueError(f"batch_size must be positive when provided, got {batch_size}")
        _validate_reg_lambda("l1_lambda", l1_lambda)
        _validate_reg_lambda("l2_lambda", l2_lambda)

        x_train, r_train, m_train = _unpack_inputs(X, rankings, item_mask)
        target_device = (
            torch.device(device) if device is not None else next(self.parameters(), x_train).device
        )
        self.to(target_device)

        x_train = x_train.to(target_device)
        r_train = r_train.to(target_device)
        m_train = m_train.to(target_device) if m_train is not None else None

        val_tensors: tuple[Tensor, Tensor, Tensor | None] | None = None
        if val_data is not None:
            xv, rv, mv = _unpack_validation_data(val_data)
            val_tensors = (
                xv.to(target_device),
                rv.to(target_device),
                mv.to(target_device) if mv is not None else None,
            )

        stopper = early_stopper if early_stopper is not None else self.early_stopper
        if stopper is not None:
            stopper.reset()

        optimizer = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)
        n_samples = x_train.shape[0]
        if n_samples == 0:
            raise ValueError("Training data must contain at least one sample.")
        eff_batch_size = min(batch_size, n_samples) if batch_size is not None else n_samples

        rng: torch.Generator | None = None
        if seed is not None:
            rng = torch.Generator(device="cpu")
            rng.manual_seed(seed)

        has_penalty = l1_lambda > 0.0 or l2_lambda > 0.0
        train_label = "train_loss" if has_penalty else "train_nll"
        train_losses: list[float] = []
        val_losses: list[float] = []
        best_loss = math.inf
        best_epoch = 0
        best_state: dict[str, Tensor] | None = None
        stopped_early = False

        for epoch in range(epochs):
            self.train()
            if eff_batch_size < n_samples:
                perm = torch.randperm(n_samples, generator=rng).to(target_device)
            else:
                perm = torch.arange(n_samples, device=target_device)

            epoch_loss_sum = 0.0
            for start in range(0, n_samples, eff_batch_size):
                batch_idx = perm[start : start + eff_batch_size]
                xb = x_train[batch_idx]
                rb = r_train[batch_idx]
                mb = m_train[batch_idx] if m_train is not None else None

                optimizer.zero_grad()
                loss = self.compute_loss(
                    xb,
                    rb,
                    item_mask=mb,
                    top_k=top_k,
                    position_weights=position_weights,
                    l1_lambda=l1_lambda,
                    l2_lambda=l2_lambda,
                    regularize_bias=regularize_bias,
                )
                loss.backward()
                if grad_clip_norm is not None:
                    nn.utils.clip_grad_norm_(self.parameters(), max_norm=grad_clip_norm)
                optimizer.step()
                epoch_loss_sum += float(loss.detach().item()) * int(batch_idx.shape[0])

            mean_train_loss = epoch_loss_sum / float(n_samples)
            train_losses.append(mean_train_loss)

            monitor_loss = mean_train_loss
            if val_tensors is not None:
                self.eval()
                with torch.no_grad():
                    xv, rv, mv = val_tensors
                    v_loss = float(
                        self.compute_loss(
                            xv,
                            rv,
                            item_mask=mv,
                            top_k=top_k,
                            position_weights=position_weights,
                        ).item()
                    )
                val_losses.append(v_loss)
                monitor_loss = v_loss

            if monitor_loss < best_loss:
                best_loss = monitor_loss
                best_epoch = epoch + 1
                if restore_best_weights:
                    best_state = copy.deepcopy(self.state_dict())

            if verbose and (epoch + 1) % 10 == 0:
                if val_tensors is not None:
                    print(
                        f"Epoch {epoch + 1}/{epochs} - {train_label}: {mean_train_loss:.4f} "
                        f"- val_nll: {monitor_loss:.4f}"
                    )
                else:
                    print(f"Epoch {epoch + 1}/{epochs} - {train_label}: {mean_train_loss:.4f}")

            if stopper is not None and stopper.early_stop(monitor_loss):
                stopped_early = True
                if verbose:
                    print(
                        f"Early stopping at epoch {epoch + 1} "
                        f"(best epoch {best_epoch}, best_nll {best_loss:.4f})"
                    )
                break

        if restore_best_weights and best_state is not None:
            self.load_state_dict(best_state)
        self.eval()

        return TrainingHistory(
            train_losses=tuple(train_losses),
            val_losses=tuple(val_losses),
            best_epoch=best_epoch,
            best_loss=best_loss,
            stopped_early=stopped_early,
        )

    def _prepare_eval_inputs(
        self,
        X: Tensor | RankedBatch,
        item_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor | None]:
        m_in: Tensor | None
        if isinstance(X, RankedBatch):
            x_in, m_in = X.features, X.item_mask
        else:
            x_in, m_in = X, item_mask
        device = next(self.parameters(), x_in).device
        return x_in.to(device), (m_in.to(device) if m_in is not None else None)

    def predict_scores(
        self,
        X: Tensor | RankedBatch,
        item_mask: Tensor | None = None,
    ) -> Tensor:
        """Return detached Plackett-Luce utility logits ``(batch_size, max_items)``."""
        x_in, m_in = self._prepare_eval_inputs(X, item_mask)
        self.eval()
        with torch.no_grad():
            return self.forward(x_in, item_mask=m_in)

    def predict(
        self,
        X: Tensor | RankedBatch,
        item_mask: Tensor | None = None,
        top_k: int | None = None,
    ) -> list[list[int]]:
        """Predict ordered valid item indices per sample (padded items excluded)."""
        if top_k is not None and top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        scores = self.predict_scores(X, item_mask=item_mask)
        _, m_in = self._prepare_eval_inputs(X, item_mask)
        mask_bool = normalize_item_mask(scores, m_in)

        sorted_indices = torch.argsort(scores, dim=1, descending=True)
        valid_counts = mask_bool.sum(dim=1).tolist()

        results: list[list[int]] = []
        for row_idx, n_valid in enumerate(valid_counts):
            limit = min(int(n_valid), top_k) if top_k is not None else int(n_valid)
            results.append(sorted_indices[row_idx, :limit].tolist())
        return results

    def predict_win_probs(
        self,
        X: Tensor | RankedBatch,
        item_mask: Tensor | None = None,
    ) -> Tensor:
        """Predict exact 1st-place probabilities ``(batch_size, max_items)``."""
        _, m_in = self._prepare_eval_inputs(X, item_mask)
        scores = self.predict_scores(X, item_mask=m_in)
        return win_probs(scores, item_mask=m_in)

    def predict_ordered_prob(
        self,
        X: Tensor | RankedBatch,
        order: Sequence[int] | Tensor,
        item_mask: Tensor | None = None,
    ) -> Tensor:
        """Predict exact Plackett-Luce probability of observing ordered prefix ``order``."""
        _, m_in = self._prepare_eval_inputs(X, item_mask)
        scores = self.predict_scores(X, item_mask=m_in)
        return ordered_subset_prob(scores, order=order, item_mask=m_in)

    def predict_unordered_prob(
        self,
        X: Tensor | RankedBatch,
        subset: Sequence[int] | Tensor,
        item_mask: Tensor | None = None,
    ) -> Tensor:
        """Predict exact probability that ``subset`` occupies the top ``k`` ranks in any order."""
        _, m_in = self._prepare_eval_inputs(X, item_mask)
        scores = self.predict_scores(X, item_mask=m_in)
        return unordered_subset_prob(scores, subset=subset, item_mask=m_in)

    def predict_subset_in_top_k_prob(
        self,
        X: Tensor | RankedBatch,
        subset: Sequence[int] | Tensor,
        top_k: int,
        n_samples: int = 20_000,
        item_mask: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Predict probability that all items in ``subset`` place within the top ``top_k``."""
        _, m_in = self._prepare_eval_inputs(X, item_mask)
        scores = self.predict_scores(X, item_mask=m_in)
        return subset_in_top_k_prob(
            scores,
            subset=subset,
            top_k=top_k,
            n_samples=n_samples,
            item_mask=m_in,
            generator=generator,
        )

    def predict_marginal_rank_probs(
        self,
        X: Tensor | RankedBatch,
        top_k: int | None = None,
        n_samples: int = 10_000,
        item_mask: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Predict marginal rank distributions ``(batch_size, max_items, K)``."""
        _, m_in = self._prepare_eval_inputs(X, item_mask)
        scores = self.predict_scores(X, item_mask=m_in)
        return marginal_rank_probs(
            scores,
            top_k=top_k,
            n_samples=n_samples,
            item_mask=m_in,
            generator=generator,
        )

    def save(self, path: str | Path) -> None:
        """Save model ``state_dict`` to ``path``."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), target)

    def load(
        self,
        path: str | Path,
        map_location: str | torch.device | None = "cpu",
    ) -> PlackettLuceModel:
        """Load model ``state_dict`` from ``path`` into this instance."""
        state = torch.load(Path(path), map_location=map_location, weights_only=True)
        self.load_state_dict(state)
        self.eval()
        return self
