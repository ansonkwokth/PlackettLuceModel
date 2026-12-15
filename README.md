# Plackett-Luce Ranking Model (`plackett-luce`)

A standalone, typed PyTorch library for **listwise learning-to-rank**, **top-$k$ permutation & subset probability estimation**, and **post-hoc score temperature calibration** under the Plackett-Luce choice model.

---

## Mathematical Formulation

Given $n$ candidate items in a list with real-valued log-utilities (scores) $s = (s_1, \dots, s_n)$, the Plackett-Luce probability of observing an ordered top-$k$ ranking prefix $\pi = (\pi_1, \dots, \pi_k)$ ($1 \le k \le n$) is:

$$P(\pi_1, \dots, \pi_k \mid s) = \prod_{r=1}^{k} \frac{\exp(s_{\pi_r})}{\sum_{j \in V \setminus \{\pi_1, \dots, \pi_{r-1}\}} \exp(s_j)}$$

where $V$ is the set of valid candidate items in that list. Note that unranked items in $V$ still enter the choice-set denominator at every stage $r$.

---

## Key Features

- **Bring Your Own PyTorch Backbone or Built-in Scorers:** Pass any custom `torch.nn.Module` (item-wise `(N, D) -> (N, 1)` or list-wise `(B, M, D), item_mask -> (B, M)`), or use built-in `LinearScorer`, `MLPScorer`, and permutation-equivariant `SetContextScorer` (self-attention across items in a list).
- **Exact Variable-Length & Partial-Ranking Masking:** Supports padded batches of variable-size candidate lists (`item_mask`) and partial top-$k$ rankings (`-1` padding) without dummy items leaking into `logsumexp` denominators or gradients.
- **Exact & Gumbel-Max Ranking Probabilities:**
  - `win_probs` — exact 1st-place distribution.
  - `ordered_subset_prob` — exact probability of an ordered prefix $(i_1, \dots, i_k)$ normalized against the full valid candidate pool.
  - `unordered_subset_prob` — exact probability that a set $\{i_1, \dots, i_k\}$ occupies the top $k$ positions in *any* order ($1 \le k \le 6$).
  - `subset_in_top_k_prob` & `marginal_rank_probs` — vectorized Gumbel-Max Monte Carlo sampling for general top-$k$ inclusion and rank marginals.
- **Model-Agnostic `TemperatureScaler`:** Calibrate raw 1D scores from *any* model (LightGBM, XGBoost, Elo, neural networks) into calibrated Plackett-Luce probabilities via `scores / tau` fitted on a validation split.
- **Typed (`py.typed`) & Minimal Dependencies:** Core package requires only `torch` and `numpy` (optional `pandas` support via `plackett-luce[dataframe]`).

---

## Installation

Install directly from GitHub with `uv` or `pip`:

```bash
# With uv
uv add "plackett-luce @ git+https://github.com/ansonkwokth/PlackettLuceModel.git"

# With pip (include optional pandas DataFrame helpers)
pip install "plackett-luce[dataframe] @ git+https://github.com/ansonkwokth/PlackettLuceModel.git"
```

For local development (uses CPU-only PyTorch wheels via `uv` by default):

```bash
git clone https://github.com/ansonkwokth/PlackettLuceModel.git
cd PlackettLuceModel
uv sync
uv run pytest
```

---

## Quickstart

### 1. Train with Built-in or Custom `nn.Module` Scorers

```python
import torch
from torch import nn

from plackett_luce import (
    EarlyStopper,
    MLPScorer,
    PlackettLuceModel,
    generate_synthetic_rankings,
)

# Variable-length candidate lists (between 6 and 12 items per query)
train_batch = generate_synthetic_rankings(num_samples=500, num_items=(6, 12), num_features=10, seed=0)
val_batch = generate_synthetic_rankings(num_samples=100, num_items=(6, 12), num_features=10, seed=1)

# Option A: Built-in MLPScorer (or LinearScorer / SetContextScorer)
scorer = MLPScorer(input_dim=10, hidden_dims=(64, 32), dropout=0.1)

# Option B: Any custom PyTorch nn.Module outputting 1 scalar per item
custom_scorer = nn.Sequential(
    nn.Linear(10, 32),
    nn.ReLU(),
    nn.Linear(32, 1),
)

model = PlackettLuceModel(
    score_model=scorer,
    early_stopper=EarlyStopper(patience=15, min_delta=1e-4),
)

history = model.fit(
    train_batch,
    val_data=val_batch,
    lr=1e-2,
    weight_decay=1e-4,
    epochs=200,
    batch_size=64,
    top_k=4,
    seed=42,
)

# Predicted rankings (padded slots automatically excluded)
top4_rankings = model.predict(val_batch, top_k=4)

# Raw 1D utility logits and probabilities
scores = model.predict_scores(val_batch)
p_win = model.predict_win_probs(val_batch)
p_exact_top3 = model.predict_ordered_prob(val_batch, order=[0, 2, 1])
p_any_top3 = model.predict_unordered_prob(val_batch, subset=[0, 2, 1])
p_pair_in_top3 = model.predict_subset_in_top_k_prob(val_batch, subset=[0, 2], top_k=3)
```

### 2. Grouped Tabular DataFrames (`pandas`)

```python
import pandas as pd
from plackett_luce import PlackettLuceModel, from_dataframe

df = pd.DataFrame(
    {
        "query_id": ["q1", "q1", "q1", "q2", "q2", "q2", "q2"],
        "feat_a": [0.8, 0.1, 0.4, 1.1, -0.3, 0.5, 0.0],
        "feat_b": [1.0, 0.5, 0.2, 0.9, 0.1, 0.4, -0.2],
        "rank": [1, 3, 2, 1, 4, 2, 3],  # 1 = 1st place; NaN allowed for unranked items
    }
)

batch = from_dataframe(
    df,
    group_col="query_id",
    feature_cols=["feat_a", "feat_b"],
    rank_col="rank",
    target_mode="item_rank",
)

model = PlackettLuceModel(input_dim=2)
model.fit(batch, epochs=100, lr=0.05)
```

### 3. Stateless Probabilities & Temperature Calibration for External Models (e.g. GBDTs)

You can calibrate scores produced by *any* external ranker (such as LightGBM or XGBoost) and compute exact or Monte Carlo Plackett-Luce probabilities without training a neural network:

```python
import torch
from plackett_luce import TemperatureScaler, ordered_subset_prob, unordered_subset_prob

# Suppose `val_scores` and `test_scores` come from an external GBDT ranker
scaler = TemperatureScaler().fit(val_scores, val_rankings, item_mask=val_mask, top_k=4)
calibrated_test_scores = scaler.transform(test_scores)

p_exact_1_2 = ordered_subset_prob(calibrated_test_scores, [0, 1], item_mask=test_mask)
p_set_1_2_3 = unordered_subset_prob(calibrated_test_scores, [0, 1, 2], item_mask=test_mask)
```

---

## Package Layout

```text
PlackettLuceModel/
├── pyproject.toml
├── src/plackett_luce/
│   ├── __init__.py       # Public package exports
│   ├── py.typed          # PEP 561 type-checking marker
│   ├── functional.py     # Stateless NLL loss, exact & Gumbel-MC probabilities
│   ├── calibration.py    # Post-hoc L-BFGS TemperatureScaler
│   ├── backbones.py      # LinearScorer, MLPScorer, SetContextScorer
│   ├── model.py          # PlackettLuceModel training, inference & persistence
│   ├── data.py           # RankedBatch, variable-length padding & DataFrame helpers
│   ├── datasets.py       # Synthetic ranking benchmark generator
│   └── utils.py          # EarlyStopper
├── examples/
│   └── quickstart.py
└── tests/
```

## Development Checks

```bash
uv run ruff check src tests
uv run mypy src tests
uv run pytest
```
