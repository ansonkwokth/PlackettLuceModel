"""Unit tests for listwise batching, padding, and DataFrame helpers."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch

from plackett_luce.data import from_dataframe, pad_ranking_groups, ranks_to_permutation


def test_ranks_to_permutation_handles_nan_and_direction() -> None:
    # Item 0: 3rd, Item 1: unranked (NaN), Item 2: 1st, Item 3: 2nd
    perm = ranks_to_permutation([3.0, math.nan, 1.0, 2.0], higher_is_better=False)
    assert perm == [2, 3, 0]

    # Higher score = better rank
    perm_scores = ranks_to_permutation([0.2, 0.9, math.nan, 0.5], higher_is_better=True)
    assert perm_scores == [1, 3, 0]


def test_pad_ranking_groups_variable_sizes() -> None:
    g0 = np.ones((3, 4), dtype=np.float32)
    g1 = np.full((5, 4), 2.0, dtype=np.float32)
    batch = pad_ranking_groups(
        features_list=[g0, g1],
        rankings_list=[[2, 0, 1], [4, 1, 0, 3, 2]],
        group_ids=["list_a", "list_b"],
    )
    assert batch.features.shape == (2, 5, 4)
    assert batch.rankings.shape == (2, 5)
    assert batch.item_mask.shape == (2, 5)
    assert batch.group_ids == ("list_a", "list_b")
    assert batch.item_mask[0].tolist() == [True, True, True, False, False]
    assert batch.rankings[0].tolist() == [2, 0, 1, -1, -1]


def test_from_dataframe_with_partial_ranks_and_inference_mode() -> None:
    df = pd.DataFrame(
        {
            "query_id": ["q1", "q1", "q1", "q2", "q2", "q2", "q2"],
            "f1": [0.1, 0.8, 0.4, 1.2, -0.5, 0.3, 0.0],
            "f2": [1.0, 2.0, 3.0, 0.5, 0.5, 1.5, 2.5],
            "finish_pos": [2.0, 1.0, np.nan, 1.0, 4.0, 2.0, 3.0],
        }
    )

    train_batch = from_dataframe(
        df,
        group_col="query_id",
        feature_cols=["f1", "f2"],
        rank_col="finish_pos",
        target_mode="item_rank",
    )
    assert train_batch.group_ids == ("q1", "q2")
    assert train_batch.features.shape == (2, 4, 2)
    assert train_batch.item_mask[0].tolist() == [True, True, True, False]
    # q1 has item 1 (1st), item 0 (2nd), item 2 (unranked -> -1)
    assert train_batch.rankings[0].tolist() == [1, 0, -1, -1]
    assert train_batch.rankings[1].tolist() == [0, 2, 3, 1]

    infer_batch = from_dataframe(df, group_col="query_id", feature_cols=["f1", "f2"])
    assert infer_batch.rankings.shape == (2, 0)
    assert torch.equal(infer_batch.item_mask, train_batch.item_mask)
