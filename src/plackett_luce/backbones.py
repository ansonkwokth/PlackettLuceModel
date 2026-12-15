"""Reusable PyTorch scoring backbones for Plackett-Luce ranking models."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import torch
from torch import Tensor, nn

ActivationName = Literal["relu", "silu", "gelu", "tanh"]


def _make_activation(name: ActivationName) -> nn.Module:
    if name == "relu":
        return nn.ReLU()
    if name == "silu":
        return nn.SiLU()
    if name == "gelu":
        return nn.GELU()
    if name == "tanh":
        return nn.Tanh()
    raise ValueError(f"Unsupported activation: {name!r}")


class LinearScorer(nn.Module):
    """Linear utility scorer ``s(x) = w^T x``.

    By default ``bias=False`` because additive constants cancel out in the
    Plackett-Luce softmax denominator within each list.
    """

    def __init__(self, input_dim: int, bias: bool = False) -> None:
        super().__init__()
        if input_dim <= 0:
            raise ValueError(f"input_dim must be positive, got {input_dim}")
        self.input_dim = input_dim
        self.linear = nn.Linear(input_dim, 1, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = self.linear(x)
        return out


class MLPScorer(nn.Module):
    """Configurable item-wise Multi-Layer Perceptron scorer."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int] = (64, 32),
        dropout: float = 0.1,
        activation: ActivationName = "silu",
        layer_norm: bool = True,
    ) -> None:
        super().__init__()
        if input_dim <= 0:
            raise ValueError(f"input_dim must be positive, got {input_dim}")
        if dropout < 0.0 or dropout >= 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")

        self.input_dim = input_dim
        layers: list[nn.Module] = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            if hidden_dim <= 0:
                raise ValueError(f"All hidden_dims must be positive, got {hidden_dim}")
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if layer_norm:
                layers.append(nn.LayerNorm(hidden_dim))
            layers.append(_make_activation(activation))
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, 1, bias=False))
        self.network = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = self.network(x)
        return out


class SetContextScorer(nn.Module):
    """Permutation-equivariant list-context Transformer scorer.

    Unlike purely item-independent scorers, ``SetContextScorer`` lets items in the
    same candidate list attend to each other's features (respecting ``item_mask``)
    before projecting each item to a 1D Plackett-Luce log-utility.
    """

    def __init__(
        self,
        input_dim: int,
        d_model: int = 64,
        num_heads: int = 4,
        num_layers: int = 1,
        dim_feedforward: int | None = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if input_dim <= 0:
            raise ValueError(f"input_dim must be positive, got {input_dim}")
        if d_model <= 0 or num_heads <= 0 or d_model % num_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be positive and divisible by num_heads ({num_heads})"
            )
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}")

        ff_dim = dim_feedforward if dim_feedforward is not None else d_model * 2
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.head = nn.Linear(d_model, 1, bias=False)

    def forward(self, x: Tensor, item_mask: Tensor | None = None) -> Tensor:
        if x.ndim != 3:
            raise ValueError(
                "SetContextScorer expects 3D input (batch, max_items, input_dim), "
                f"got {tuple(x.shape)}"
            )
        h = self.input_proj(x)
        padding_mask: Tensor | None = None
        if item_mask is not None:
            valid = item_mask.to(device=x.device, dtype=torch.bool)
            # Prevent all-True key_padding_mask rows from causing NaNs in attention softmax.
            has_any_valid = valid.any(dim=1, keepdim=True)
            safe_valid = valid | (~has_any_valid)
            padding_mask = ~safe_valid
        encoded: Tensor = self.encoder(h, src_key_padding_mask=padding_mask)
        scores: Tensor = self.head(encoded).squeeze(-1)
        return scores
