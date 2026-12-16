"""Variable-length listwise batching, padding, and DataFrame conversion helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch
from torch import Tensor

if TYPE_CHECKING:
    import pandas as pd


@dataclass(frozen=True)
class RankedBatch:
    """Padded batch of variable-length candidate lists.

    Attributes:
        features: Float32 tensor of shape ``(n_groups, max_items, n_features)``.
        rankings: Int64 tensor of shape ``(n_groups, max_ranked)`` containing
            0-based item indices in rank order, padded with ``-1``. When built in
            inference mode (no target rankings), shape is ``(n_groups, 0)``.
        item_mask: Boolean tensor of shape ``(n_groups, max_items)`` with ``True``
            for valid candidate items and ``False`` for padded slots.
        group_ids: Optional tuple of original group identifiers aligned with axis 0.
    """

    features: Tensor
    rankings: Tensor
    item_mask: Tensor
    group_ids: tuple[object, ...] | None = None


def ranks_to_permutation(
    item_ranks: Sequence[int | float] | np.ndarray,
    higher_is_better: bool = False,
) -> list[int]:
    """Convert per-item rank numbers or relevance values into a 0-based item order.

    Items with ``NaN`` (or non-finite) values are treated as unranked: they are
    omitted from the returned permutation so they remain in the candidate pool mask
    without contributing a ranking numerator term.

    Args:
        item_ranks: 1D sequence of per-item ordinal ranks (e.g. ``[3, 1, 2]`` where
            ``1`` is best when ``higher_is_better=False``) or relevance scores.
        higher_is_better: Set ``True`` if larger values correspond to better ranks.

    Returns:
        Ordered list of 0-based item indices from best rank to worst among ranked items.
    """
    scored_items: list[tuple[float, int]] = []
    for idx, raw_val in enumerate(item_ranks):
        val = float(raw_val)
        if not math.isfinite(val):
            continue
        sort_key = -val if higher_is_better else val
        scored_items.append((sort_key, idx))
    scored_items.sort(key=lambda pair: (pair[0], pair[1]))
    return [idx for _, idx in scored_items]


def pad_ranking_groups(
    features_list: Sequence[np.ndarray | Tensor | Sequence[Sequence[float]]],
    rankings_list: Sequence[Sequence[int] | np.ndarray | Tensor] | None = None,
    group_ids: Sequence[object] | None = None,
) -> RankedBatch:
    """Pad variable-length per-group feature matrices and permutations into tensors."""
    n_groups = len(features_list)
    if n_groups == 0:
        raise ValueError("features_list must be non-empty")
    if rankings_list is not None and len(rankings_list) != n_groups:
        raise ValueError(
            f"rankings_list length ({len(rankings_list)}) must match features_list ({n_groups})"
        )
    if group_ids is not None and len(group_ids) != n_groups:
        raise ValueError(
            f"group_ids length ({len(group_ids)}) must match features_list ({n_groups})"
        )

    np_features: list[np.ndarray] = []
    n_features: int | None = None
    max_items = 0

    for g_idx, feat in enumerate(features_list):
        arr = (
            feat.detach().cpu().numpy().astype(np.float32, copy=False)
            if isinstance(feat, Tensor)
            else np.asarray(feat, dtype=np.float32)
        )
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError(
                f"Group {g_idx} feature array must be 2D with >= 1 item, got shape {arr.shape}"
            )
        if n_features is None:
            n_features = int(arr.shape[1])
        elif arr.shape[1] != n_features:
            raise ValueError(
                f"Inconsistent feature count in group {g_idx}: "
                f"expected {n_features}, got {arr.shape[1]}"
            )
        max_items = max(max_items, int(arr.shape[0]))
        np_features.append(arr)

    assert n_features is not None
    X_padded = np.zeros((n_groups, max_items, n_features), dtype=np.float32)
    mask_padded = np.zeros((n_groups, max_items), dtype=bool)

    for g_idx, arr in enumerate(np_features):
        n_items = arr.shape[0]
        X_padded[g_idx, :n_items, :] = np.nan_to_num(arr, nan=0.0)
        mask_padded[g_idx, :n_items] = True

    if rankings_list is None:
        rankings_tensor = torch.empty((n_groups, 0), dtype=torch.long)
    else:
        parsed_rankings: list[np.ndarray] = []
        max_ranked = 0
        for g_idx, r in enumerate(rankings_list):
            r_arr = (
                r.detach().cpu().numpy().astype(np.int64, copy=False)
                if isinstance(r, Tensor)
                else np.asarray(r, dtype=np.int64)
            )
            if r_arr.ndim != 1:
                raise ValueError(f"Group {g_idx} ranking must be 1D, got shape {r_arr.shape}")
            valid_r = r_arr[r_arr >= 0]
            n_items = np_features[g_idx].shape[0]
            if bool(((valid_r < 0) | (valid_r >= n_items)).any()):
                raise ValueError(
                    f"Group {g_idx} ranking index out of bounds for group with {n_items} items."
                )
            if len(np.unique(valid_r)) != len(valid_r):
                raise ValueError(f"Group {g_idx} ranking contains duplicate item indices.")
            max_ranked = max(max_ranked, int(r_arr.shape[0]))
            parsed_rankings.append(r_arr)

        rankings_padded = np.full((n_groups, max(max_ranked, max_items)), -1, dtype=np.int64)
        for g_idx, r_arr in enumerate(parsed_rankings):
            if r_arr.shape[0] > 0:
                rankings_padded[g_idx, : r_arr.shape[0]] = r_arr
        rankings_tensor = torch.from_numpy(rankings_padded)

    return RankedBatch(
        features=torch.from_numpy(X_padded),
        rankings=rankings_tensor,
        item_mask=torch.from_numpy(mask_padded),
        group_ids=tuple(group_ids) if group_ids is not None else None,
    )


def from_dataframe(
    df: pd.DataFrame,
    group_col: str,
    feature_cols: Sequence[str],
    rank_col: str | None = None,
    target_mode: Literal["item_rank", "permutation"] = "item_rank",
    higher_is_better: bool = False,
) -> RankedBatch:
    """Convert a grouped tabular DataFrame into a padded ``RankedBatch``.

    Args:
        df: Input pandas DataFrame where each row is an item inside ``group_col``.
        group_col: Column identifying each ranking list / query / event.
        feature_cols: Ordered list of numeric feature column names.
        rank_col: Optional target column. Omit (``None``) for inference batches.
        target_mode:
            - ``"item_rank"`` (default): ``rank_col`` holds each row's own ordinal rank
              (``1`` = 1st place, ``NaN`` = unranked) or score (when ``higher_is_better=True``).
            - ``"permutation"``: ``rank_col`` already stores 0-based permutation indices
              for the group.
        higher_is_better: Only used when ``target_mode="item_rank"``.

    Returns:
        ``RankedBatch`` ready for ``PlackettLuceModel.fit`` or ``predict``.
    """
    if df.empty:
        raise ValueError("Input DataFrame is empty")
    if not feature_cols:
        raise ValueError("feature_cols must be non-empty")
    missing_cols = [c for c in (group_col, *feature_cols) if c not in df.columns]
    if rank_col is not None and rank_col not in df.columns:
        missing_cols.append(rank_col)
    if missing_cols:
        raise ValueError(f"Missing columns in DataFrame: {missing_cols}")
    if target_mode not in ("item_rank", "permutation"):
        raise ValueError(f"Unsupported target_mode: {target_mode!r}")

    features_list: list[np.ndarray] = []
    rankings_list: list[list[int] | np.ndarray] | None = [] if rank_col is not None else None
    group_ids: list[object] = []

    feature_col_list = list(feature_cols)
    for gid, group_df in df.groupby(group_col, sort=False):
        group_ids.append(gid)
        features_list.append(group_df[feature_col_list].to_numpy(dtype=np.float32, copy=True))
        if rank_col is not None and rankings_list is not None:
            raw_targets = group_df[rank_col].to_numpy()
            if target_mode == "item_rank":
                rankings_list.append(
                    ranks_to_permutation(raw_targets, higher_is_better=higher_is_better)
                )
            else:
                float_targets = np.asarray(raw_targets, dtype=np.float64)
                clean_targets = np.where(np.isfinite(float_targets), float_targets, -1.0)
                rankings_list.append(clean_targets.astype(np.int64))

    return pad_ranking_groups(
        features_list=features_list,
        rankings_list=rankings_list,
        group_ids=group_ids,
    )
