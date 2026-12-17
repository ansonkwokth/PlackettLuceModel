"""Regularization tuning & coefficient path example for PlackettLuceModel.

Demonstrates L1 (Lasso), L2 (Ridge), and Elastic-Net regularization on synthetic
Plackett-Luce rankings with correlated input features and irrelevant noise:

- Sweeps ``alpha`` on a log scale for L2 and L1 and plots coefficients vs. ``alpha``
  alongside unpenalized validation NLL.
- Runs a compact Elastic-Net grid over ``(alpha, l1_ratio)`` where
  ``l1_lambda = alpha * l1_ratio`` and ``l2_lambda = alpha * (1 - l1_ratio)``.

Requires the optional ``diagnostics`` extra (``matplotlib``).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from plackett_luce import (
    LinearScorer,
    PlackettLuceModel,
    RankedBatch,
    sample_rankings,
)

FEATURE_NAMES: tuple[str, ...] = (
    "x0 (corr A, true=0.9)",
    "x1 (corr A, true=0.0)",
    "x2 (indep, true=-0.8)",
    "x3 (corr B, true=0.5)",
    "x4 (corr B, true=0.5)",
    "x5 (noise)",
    "x6 (noise)",
    "x7 (noise)",
)

TRUE_WEIGHTS = torch.tensor([0.9, 0.0, -0.8, 0.5, 0.5, 0.0, 0.0, 0.0], dtype=torch.float32)


def simulate_correlated_rankings(
    num_lists: int,
    num_items: int,
    seed: int,
    rho_a: float = 0.95,
    rho_b: float = 0.85,
) -> RankedBatch:
    """Generate Plackett-Luce rankings with two correlated pairs and three noise features."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    z = torch.randn((num_lists, num_items, len(TRUE_WEIGHTS)), generator=gen, dtype=torch.float32)
    x = z.clone()
    # Pair A: strongly correlated (rho_a)
    x[..., 1] = rho_a * z[..., 0] + float(np.sqrt(1.0 - rho_a**2)) * z[..., 1]
    # Pair B: moderately correlated (rho_b)
    x[..., 4] = rho_b * z[..., 3] + float(np.sqrt(1.0 - rho_b**2)) * z[..., 4]

    utilities = x @ TRUE_WEIGHTS
    rankings = torch.stack(
        [
            sample_rankings(utilities[i], n_samples=1, generator=gen).squeeze(0)
            for i in range(num_lists)
        ],
        dim=0,
    )
    item_mask = torch.ones((num_lists, num_items), dtype=torch.bool)
    return RankedBatch(features=x, rankings=rankings, item_mask=item_mask)


def fit_linear_pl(
    train_batch: RankedBatch,
    val_batch: RankedBatch,
    *,
    l1_lambda: float = 0.0,
    l2_lambda: float = 0.0,
    lr: float = 0.03,
    epochs: int = 300,
    seed: int = 0,
) -> tuple[np.ndarray, float]:
    """Fit a zero-initialized LinearScorer and return (weights, best_val_nll)."""
    scorer = LinearScorer(input_dim=train_batch.features.shape[-1], bias=False)
    with torch.no_grad():
        scorer.linear.weight.zero_()

    model = PlackettLuceModel(score_model=scorer)
    history = model.fit(
        train_batch,
        val_data=val_batch,
        lr=lr,
        weight_decay=0.0,  # Avoid double-shrinking alongside explicit l2_lambda.
        l1_lambda=l1_lambda,
        l2_lambda=l2_lambda,
        epochs=epochs,
        restore_best_weights=True,
        seed=seed,
    )
    weights = scorer.linear.weight.detach().squeeze(0).cpu().numpy()
    return weights, history.best_loss


def sweep_regularization_path(
    train_batch: RankedBatch,
    val_batch: RankedBatch,
    alphas: np.ndarray,
    *,
    penalty: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Sweep ``alphas`` for ``penalty in {'l1', 'l2'}``."""
    coefs: list[np.ndarray] = []
    val_nlls: list[float] = []
    for alpha in alphas:
        if penalty == "l1":
            w, nll = fit_linear_pl(train_batch, val_batch, l1_lambda=float(alpha))
        elif penalty == "l2":
            w, nll = fit_linear_pl(train_batch, val_batch, l2_lambda=float(alpha))
        else:
            raise ValueError(f"Unsupported penalty: {penalty!r}")
        coefs.append(w)
        val_nlls.append(nll)
    return np.vstack(coefs), np.asarray(val_nlls, dtype=np.float64)


def run_example(output_path: Path) -> None:
    train_batch = simulate_correlated_rankings(num_lists=180, num_items=6, seed=42)
    val_batch = simulate_correlated_rankings(num_lists=500, num_items=6, seed=123)

    # Unregularized baseline
    w_base, nll_base = fit_linear_pl(train_batch, val_batch)

    # 1D coefficient paths for L2 (Ridge) and L1 (Lasso)
    alphas = np.logspace(-4, 0.3, 18)
    coefs_l2, nll_l2 = sweep_regularization_path(train_batch, val_batch, alphas, penalty="l2")
    coefs_l1, nll_l1 = sweep_regularization_path(train_batch, val_batch, alphas, penalty="l1")

    best_l2_idx = int(np.argmin(nll_l2))
    best_l1_idx = int(np.argmin(nll_l1))

    # 2D Elastic-Net grid: l1 = alpha * l1_ratio, l2 = alpha * (1 - l1_ratio)
    en_alphas = np.logspace(-3.5, -0.3, 9)
    l1_ratios = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    en_nll_grid = np.empty((len(l1_ratios), len(en_alphas)), dtype=np.float64)
    best_en = (float("inf"), 0.0, 0.0, np.zeros(len(FEATURE_NAMES)))

    for i, ratio in enumerate(l1_ratios):
        for j, alpha in enumerate(en_alphas):
            l1 = float(alpha * ratio)
            l2 = float(alpha * (1.0 - ratio))
            w, nll = fit_linear_pl(train_batch, val_batch, l1_lambda=l1, l2_lambda=l2)
            en_nll_grid[i, j] = nll
            if nll < best_en[0]:
                best_en = (nll, l1, l2, w)

    # Print summary
    print("Regularization Tuning Summary (correlated features, rho_A=0.95, rho_B=0.85)")
    print("-" * 78)
    print(
        f"{'Model':<16} | {'l1':>8} | {'l2':>8} | {'Val NLL':>8} | "
        f"{'||w||2':>7} | {'|w0-w1|':>7}"
    )
    print("-" * 78)
    rows = [
        ("Unregularized", 0.0, 0.0, nll_base, w_base),
        (
            "Best L2 (Ridge)",
            0.0,
            float(alphas[best_l2_idx]),
            float(nll_l2[best_l2_idx]),
            coefs_l2[best_l2_idx],
        ),
        (
            "Best L1 (Lasso)",
            float(alphas[best_l1_idx]),
            0.0,
            float(nll_l1[best_l1_idx]),
            coefs_l1[best_l1_idx],
        ),
        ("Best Elastic-Net", best_en[1], best_en[2], best_en[0], best_en[3]),
    ]
    for label, l1, l2, nll, w in rows:
        print(
            f"{label:<16} | {l1:>8.4f} | {l2:>8.4f} | {nll:>8.4f} | "
            f"{float(np.linalg.norm(w)):>7.3f} | {abs(float(w[0] - w[1])):>7.3f}"
        )
    print("-" * 78)
    print("\nFitted coefficients:")
    header = f"{'Feature':<24} | {'True':>6} | {'None':>7} | {'L2':>7} | {'L1':>7} | {'ENet':>7}"
    print(header)
    print("-" * len(header))
    for k, name in enumerate(FEATURE_NAMES):
        print(
            f"{name:<24} | {float(TRUE_WEIGHTS[k]):>6.2f} | {w_base[k]:>7.3f} | "
            f"{coefs_l2[best_l2_idx, k]:>7.3f} | {coefs_l1[best_l1_idx, k]:>7.3f} | "
            f"{best_en[3][k]:>7.3f}"
        )
    print(
        "\nNote: With AdamW, L1 shrinks weights close to zero rather than exact 0.0 "
        "(use a small threshold or proximal SGD if exact sparsity is needed)."
    )

    # Plot 2x2 report
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    colors = plt.get_cmap("tab10")(np.arange(len(FEATURE_NAMES)))

    # 1. L2 coefficient path
    ax = axes[0, 0]
    for k, name in enumerate(FEATURE_NAMES):
        ls = "--" if "noise" in name else "-"
        ax.plot(alphas, coefs_l2[:, k], label=name, color=colors[k], linestyle=ls, lw=1.8)
    ax.axvline(
        alphas[best_l2_idx],
        color="black",
        linestyle=":",
        lw=1.2,
        label=f"best alpha={alphas[best_l2_idx]:.3g}",
    )
    ax.axhline(0.0, color="gray", lw=0.7, alpha=0.6)
    ax.set_xscale("log")
    ax.set_title("L2 (Ridge) Coefficient Path")
    ax.set_xlabel("alpha (l2_lambda)")
    ax.set_ylabel("Coefficient value")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.5, loc="upper right")

    # 2. L1 coefficient path
    ax = axes[0, 1]
    for k, name in enumerate(FEATURE_NAMES):
        ls = "--" if "noise" in name else "-"
        ax.plot(alphas, coefs_l1[:, k], label=name, color=colors[k], linestyle=ls, lw=1.8)
    ax.axvline(
        alphas[best_l1_idx],
        color="black",
        linestyle=":",
        lw=1.2,
        label=f"best alpha={alphas[best_l1_idx]:.3g}",
    )
    ax.axhline(0.0, color="gray", lw=0.7, alpha=0.6)
    ax.set_xscale("log")
    ax.set_title("L1 (Lasso) Coefficient Path")
    ax.set_xlabel("alpha (l1_lambda)")
    ax.set_ylabel("Coefficient value")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.5, loc="upper right")

    # 3. Validation NLL vs alpha
    ax = axes[1, 0]
    ax.plot(alphas, nll_l2, marker="o", ms=4, lw=1.8, label="L2 (Ridge)")
    ax.plot(alphas, nll_l1, marker="s", ms=4, lw=1.8, label="L1 (Lasso)")
    ax.axhline(
        nll_base, color="gray", linestyle="--", lw=1.2, label=f"Unregularized ({nll_base:.4f})"
    )
    ax.scatter([alphas[best_l2_idx]], [nll_l2[best_l2_idx]], color="C0", s=70, zorder=5)
    ax.scatter([alphas[best_l1_idx]], [nll_l1[best_l1_idx]], color="C1", s=70, zorder=5)
    ax.set_xscale("log")
    ax.set_title("Validation NLL vs. alpha (unpenalized)")
    ax.set_xlabel("alpha")
    ax.set_ylabel("Validation NLL")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5)

    # 4. Elastic-Net validation NLL heatmap
    ax = axes[1, 1]
    im = ax.imshow(en_nll_grid, aspect="auto", origin="lower", cmap="viridis_r")
    ax.set_xticks(np.arange(len(en_alphas)))
    ax.set_xticklabels([f"{a:.1e}" for a in en_alphas], rotation=40, ha="right", fontsize=8)
    ax.set_yticks(np.arange(len(l1_ratios)))
    ax.set_yticklabels([f"{r:.2f}" for r in l1_ratios])
    ax.set_title("Elastic-Net Validation NLL Grid")
    ax.set_xlabel("alpha (l1_lambda + l2_lambda)")
    ax.set_ylabel("l1_ratio")
    fig.colorbar(im, ax=ax, label="Validation NLL")

    best_i, best_j = np.unravel_index(int(np.argmin(en_nll_grid)), en_nll_grid.shape)
    ax.scatter([best_j], [best_i], marker="*", s=180, color="red", edgecolor="white", lw=0.8)

    fig.suptitle("Plackett-Luce Regularization Tuning on Correlated Features", fontsize=13)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    print(f"\nSaved regularization plot to: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("regularization_path.png"),
        help="Output path for the 2x2 regularization path & tuning PNG figure.",
    )
    args = parser.parse_args()
    run_example(args.output)


if __name__ == "__main__":
    main()
