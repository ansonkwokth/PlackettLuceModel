# Plackett-Luce Ranking Model (`plackett-luce`)

A standalone, typed PyTorch library for **listwise learning-to-rank**, **top-$k$ permutation & subset probability estimation**, and **post-hoc score temperature calibration** under the Plackett-Luce choice model.

---

## Mathematical Formulation

### 1. Likelihood & Partial (Top-$k$) Rankings

Given a list of candidate items $V$ with real-valued log-utilities (scores) $s = (s_1, \dots, s_n)$, the Plackett-Luce model defines a sequential sampling-without-replacement process. At each stage $r = 1, \dots, k$ ($1 \le k \le |V|$), the next ranked item $\pi_r$ is drawn from the remaining candidate pool $R_r = V \setminus \{\pi_1, \dots, \pi_{r-1}\}$ with softmax probability proportional to $\exp(s_j)$:

$$P(\pi_1, \dots, \pi_k \mid s) = \prod_{r=1}^{k} \frac{\exp(s_{\pi_r})}{\sum_{j \in V \setminus \{\pi_1, \dots, \pi_{r-1}\}} \exp(s_j)}$$

The corresponding (optionally position-weighted) negative log-likelihood minimized during training is:

$$\mathcal{L}(s, \pi) = \sum_{r=1}^{k} w_r \left( \log \sum_{j \in R_r} \exp(s_j) - s_{\pi_r} \right)$$

with default weights $w_r = 1$.

> **Important (Partial Rankings vs. Padding):**
> - **Unranked valid items** (items in $V$ that did not finish in the observed top $k$) **remain in the denominator** $R_r$ at every stage $r$. This is exact marginalization over all completions of the tail ranking.
> - **Padded dummy slots** (`item_mask == False`) are excluded from $V$ and never enter any denominator or gradient.

### 2. Identifiability (Shift Invariance vs. Scale)

- **Shift-invariant:** Adding any list-level constant $c$ to all scores ($s_j \mapsto s_j + c$) cancels out in every softmax ratio. For this reason, built-in scorers (`LinearScorer`, `MLPScorer`, `SetContextScorer`) default to `bias=False` on their final projection layer.
- **Scale-identifiable:** Multiplying scores by a positive constant ($s_j \mapsto s_j / \tau$) changes the sharpness/entropy of the ranking distribution. As $\tau \to 0^+$, the distribution concentrates on the deterministic argmax ordering; as $\tau \to \infty$, it approaches the uniform distribution over permutations.

### 3. Exact & Gumbel-Max Probability Queries

- **1st-place (win) probability (`win_probs`):**
  $$P(\pi_1 = i \mid s) = \frac{\exp(s_i)}{\sum_{j \in V} \exp(s_j)} \cdot \mathbb{1}[i \in V]$$
- **Ordered top-$k$ prefix (`ordered_subset_prob`):** Computes $P(\pi_1 = i_1, \dots, \pi_k = i_k \mid s)$ directly in log-space, normalizing against all remaining items in $V$ at every stage.
- **Unordered top-$k$ set (`unordered_subset_prob`):** Computes the exact probability that a set $S$ of size $k$ ($1 \le k \le 6$) occupies the top $k$ ranks in *any* order by summing over all $k!$ permutations:
  $$P(\{\pi_1, \dots, \pi_k\} = S \mid s) = \sum_{\sigma \in \operatorname{Perm}(S)} P(\pi_1 = \sigma_1, \dots, \pi_k = \sigma_k \mid s)$$
- **Gumbel-Max Monte Carlo (`sample_rankings`, `subset_in_top_k_prob`, `marginal_rank_probs`):** By the Thurstone-Gumbel (Yellott) equivalence, perturbing scores with i.i.d. standard Gumbel noise $G_i = -\log(-\log U_i)$, $U_i \sim \operatorname{Uniform}(0, 1)$, and sorting $s_i + G_i$ in descending order produces exact draws from $P(\pi \mid s)$ in vectorized $O(n \log n)$ time.
  - `subset_in_top_k_prob` uses exact enumeration when $|S| = k \le 6$ and Gumbel-Max Monte Carlo otherwise. If a list has fewer than $k$ valid items ($|V| < k$) and $S \subseteq V$, every item in $S$ is guaranteed to finish within the top $k$ (probability `1.0`).
  - `marginal_rank_probs` computes rank 1 analytically via `win_probs` and ranks $2 \dots K$ via Gumbel-Max sampling.

### 4. Convex Post-Hoc Temperature Calibration (`TemperatureScaler`)

Given fixed scores $s$ from *any* external ranker (LightGBM, XGBoost, Elo, neural network), calibrating $s \mapsto s / \tau = \beta s$ minimizes:

$$f(\beta) = \mathcal{L}(\beta s, \pi), \quad \beta = \frac{1}{\tau} \in \left[\frac{1}{\tau_{\max}}, \frac{1}{\tau_{\min}}\right]$$

Because $\log \sum_{j \in R_r} \exp(\beta s_j)$ is convex in $\beta$ and $-\beta s_{\pi_r}$ is linear in $\beta$, $f(\beta)$ is **globally convex** in $\beta$. `TemperatureScaler.fit` solves $f'(\beta) = 0$ via safeguarded secant/bisection in $\log \beta$, guaranteeing the global optimum on $[\tau_{\min}, \tau_{\max}]$ without flat-clamp gradient traps.

---

## Data & Masking Conventions

| Tensor / Field | Shape | Dtype | Meaning |
|---|---|---|---|
| `features` (`X`) | `(B, M, D)` | `float32` | Padded item feature matrices (`B` lists, max `M` items, `D` features). |
| `rankings` | `(B, K)` | `int64` | 0-based item indices ordered from 1st place onward. Trailing `-1` entries denote padded or unranked positions (non-trailing `-1` entries raise `ValueError`). |
| `item_mask` | `(B, M)` | `bool` | `True` for valid candidate items in $V$, `False` for padded slots. Non-contiguous masks are supported. |

- **`from_dataframe` target modes:**
  - `target_mode="item_rank"` (default): `rank_col` stores each row's ordinal rank (`1` = 1st place when `higher_is_better=False`) or relevance score (`higher_is_better=True`). `NaN` / non-finite values mark unranked items (kept in `item_mask`, omitted from `rankings`). Ties are broken deterministically by input row order.
  - `target_mode="permutation"`: `rank_col` already contains 0-based item indices in rank order (`NaN` or negative values become `-1`).

---

## Choosing a Scoring Backbone

| Scorer | Input Signature | Best For |
|---|---|---|
| `LinearScorer(input_dim)` | `(N, D) -> (N, 1)` | Fast, interpretable baseline; convex MLE in parameters. |
| `MLPScorer(input_dim, hidden_dims, ...)` | `(N, D) -> (N, 1)` | Nonlinear feature interactions per item (with optional `LayerNorm` & dropout). |
| `SetContextScorer(input_dim, d_model, ...)` | `(B, M, D), item_mask -> (B, M)` | Permutation-equivariant self-attention across items when an item's strength depends on the competing field. |
| Custom `nn.Module` | `(N, D) -> (N, 1)` or `(B, M, D), item_mask -> (B, M)` | Any custom PyTorch architecture. Item-wise models only receive unmasked valid items (`X[item_mask]`), so stateful layers like `BatchNorm1d` are invariant to padding. |

---

## Public API Summary

- **Stateless functions (`plackett_luce.functional`):** `plackett_luce_nll`, `win_probs`, `ordered_subset_prob`, `unordered_subset_prob`, `subset_in_top_k_prob`, `marginal_rank_probs`, `sample_rankings`, `normalize_item_mask`.
- **Estimator (`plackett_luce.model`):** `PlackettLuceModel` (`fit`, `predict`, `predict_scores`, `predict_win_probs`, `predict_ordered_prob`, `predict_unordered_prob`, `predict_subset_in_top_k_prob`, `predict_marginal_rank_probs`, `save`, `load`) and `TrainingHistory`.
- **Backbones (`plackett_luce.backbones`):** `LinearScorer`, `MLPScorer`, `SetContextScorer`.
- **Calibration (`plackett_luce.calibration`):** `TemperatureScaler` (`fit`, `transform`, `state_dict`, `load_state_dict`).
- **Data & Synthetic Benchmarks (`plackett_luce.data`, `plackett_luce.datasets`):** `RankedBatch`, `from_dataframe`, `pad_ranking_groups`, `ranks_to_permutation`, `generate_synthetic_rankings`.
- **Utilities (`plackett_luce.utils`):** `EarlyStopper`.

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
    weight_decay=1e-4,  # Or use explicit l1_lambda / l2_lambda (avoid combining with weight_decay)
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
│   ├── calibration.py    # Post-hoc convex TemperatureScaler
│   ├── backbones.py      # LinearScorer, MLPScorer, SetContextScorer
│   ├── model.py          # PlackettLuceModel training, inference & persistence
│   ├── data.py           # RankedBatch, variable-length padding & DataFrame helpers
│   ├── datasets.py       # Synthetic ranking benchmark generator
│   └── utils.py          # EarlyStopper
├── examples/
│   ├── quickstart.py
│   └── regularization_tuning.py
├── scripts/
│   └── diagnose_pl_calibration.py
└── tests/
```

## Diagnostics

Run the synthetic nonlinear benchmark and calibration diagnostic script to generate a 2x3 visual report (`pl_diagnostics.png`):

```bash
uv run python scripts/diagnose_pl_calibration.py
```

![Plackett-Luce Calibration Diagnostics](pl_diagnostics.png)

To tune explicit L1/L2/Elastic-Net penalties (`l1_lambda`, `l2_lambda`, `regularize_bias`) on correlated features and plot the coefficient paths vs. `alpha` (`regularization_path.png`):

```bash
uv run python examples/regularization_tuning.py
```

## Development Checks

```bash
uv run ruff check src tests
uv run mypy src tests
uv run pytest
```
