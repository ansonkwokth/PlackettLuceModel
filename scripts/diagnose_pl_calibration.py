"""Diagnostic verification & 2x3 visual calibration report for PlackettLuceModel."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import Tensor

from plackett_luce import (
    EarlyStopper,
    MLPScorer,
    PlackettLuceModel,
    RankedBatch,
    TemperatureScaler,
    marginal_rank_probs,
    pad_ranking_groups,
    plackett_luce_nll,
    sample_rankings,
    win_probs,
)


def nonlinear_utility(x: Tensor) -> Tensor:
    """Ground-truth nonlinear utility g(x) with sinusoidal, interaction, and quadratic terms."""
    return (
        1.2 * torch.sin(2.0 * x[:, 0])
        + 1.0 * x[:, 1] * x[:, 2]
        + 0.6 * (x[:, 3] ** 2)
        - 0.8 * x[:, 4]
        + 0.5 * torch.cos(x[:, 5])
    )


def simulate_split(
    num_lists: int,
    seed: int,
    min_items: int = 6,
    max_items: int = 12,
    num_features: int = 6,
) -> tuple[RankedBatch, Tensor]:
    """Generate variable-length Plackett-Luce lists and padded ground-truth utilities."""
    gen = torch.Generator().manual_seed(seed)
    features_list: list[Tensor] = []
    rankings_list: list[Tensor] = []
    utilities_list: list[Tensor] = []

    for _ in range(num_lists):
        n = int(torch.randint(min_items, max_items + 1, (1,), generator=gen).item())
        x = torch.randn((n, num_features), generator=gen, dtype=torch.float32)
        u = nonlinear_utility(x)
        ranking = sample_rankings(u, n_samples=1, generator=gen).squeeze(0)
        features_list.append(x)
        rankings_list.append(ranking)
        utilities_list.append(u)

    batch = pad_ranking_groups(features_list, rankings_list)
    true_scores = torch.full(batch.features.shape[:2], -torch.inf, dtype=torch.float32)
    for i, u in enumerate(utilities_list):
        true_scores[i, : u.shape[0]] = u
    return batch, true_scores


def group_center_scores(scores: Tensor, item_mask: Tensor) -> np.ndarray:
    """Within-group mean-center valid item scores and concatenate into a 1D numpy array."""
    chunks: list[np.ndarray] = []
    for i in range(scores.shape[0]):
        s_valid = scores[i][item_mask[i]].detach().cpu().to(torch.float64).numpy()
        chunks.append(s_valid - s_valid.mean())
    return np.concatenate(chunks, axis=0)


def stage_conditional_nlls(
    scores: Tensor,
    rankings: Tensor,
    item_mask: Tensor,
    top_k: int = 3,
) -> list[float]:
    """Compute per-stage conditional NLL for stages r = 1..top_k."""
    stage_losses: list[float] = []
    for stage in range(top_k):
        weights = [1.0 if r == stage else 0.0 for r in range(top_k)]
        loss = plackett_luce_nll(
            scores,
            rankings,
            item_mask=item_mask,
            top_k=top_k,
            position_weights=weights,
            reduction="mean",
        )
        stage_losses.append(float(loss.item()))
    return stage_losses


def ranking_accuracy_metrics(
    scores: Tensor,
    rankings: Tensor,
    item_mask: Tensor,
    top_k: int = 3,
) -> tuple[float, float]:
    """Compute Exact Top-k Accuracy and Set Recall@k."""
    masked = scores.masked_fill(~item_mask, -torch.inf)
    k = min(top_k, masked.shape[1])
    pred_topk = torch.topk(masked, k=k, dim=1).indices.cpu().numpy()
    true_topk = rankings[:, :top_k].cpu().numpy()
    valid_counts = item_mask.sum(dim=1).cpu().tolist()

    exact_hits = 0
    recall_sum = 0.0
    evaluated_groups = 0
    n_groups = pred_topk.shape[0]
    for i in range(n_groups):
        n_valid = min(int(valid_counts[i]), k)
        p_row = pred_topk[i].tolist()[:n_valid]
        t_row = [idx for idx in true_topk[i].tolist() if idx >= 0]
        if not t_row:
            continue
        evaluated_groups += 1
        if len(p_row) >= len(t_row) and p_row[: len(t_row)] == t_row:
            exact_hits += 1
        recall_sum += len(set(p_row) & set(t_row)) / float(len(t_row))
    if evaluated_groups == 0:
        return 0.0, 0.0
    return exact_hits / float(evaluated_groups), recall_sum / float(evaluated_groups)


def collect_win_calibration_pairs(
    scores: Tensor,
    rankings: Tensor,
    item_mask: Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (predicted P(win), binary observed win) over all valid items."""
    probs = win_probs(scores, item_mask=item_mask).cpu().to(torch.float64)
    winners = rankings[:, 0].cpu()
    targets = torch.zeros_like(probs)
    valid_winners = winners >= 0
    targets[torch.arange(probs.shape[0])[valid_winners], winners[valid_winners]] = 1.0

    mask_cpu = item_mask.cpu()
    return probs[mask_cpu].numpy(), targets[mask_cpu].numpy()


def collect_pooled_stage_calibration_pairs(
    scores: Tensor,
    rankings: Tensor,
    item_mask: Tensor,
    top_k: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Return pooled conditional choice probabilities P(pi_r = i | R_r) and binary outcomes."""
    scores_cpu = scores.detach().cpu().to(torch.float64)
    ranks_cpu = rankings.detach().cpu()
    available = item_mask.detach().cpu().clone()

    pred_list: list[np.ndarray] = []
    obs_list: list[np.ndarray] = []

    for stage in range(top_k):
        chosen = ranks_cpu[:, stage]
        for b in range(scores_cpu.shape[0]):
            c_idx = int(chosen[b].item())
            if c_idx < 0:
                continue
            avail_idx = torch.nonzero(available[b], as_tuple=False).squeeze(1)
            if avail_idx.numel() == 0:
                continue
            stage_probs = torch.softmax(scores_cpu[b, avail_idx], dim=0).numpy()
            stage_obs = (avail_idx.numpy() == c_idx).astype(np.float64)
            pred_list.append(stage_probs)
            obs_list.append(stage_obs)
            available[b, c_idx] = False

    return np.concatenate(pred_list, axis=0), np.concatenate(obs_list, axis=0)


def collect_topk_inclusion_calibration_pairs(
    scores: Tensor,
    rankings: Tensor,
    item_mask: Tensor,
    top_k: int = 3,
    n_samples: int = 20_000,
    seed: int = 999,
) -> tuple[np.ndarray, np.ndarray]:
    """Return marginal P(item in top_k) and binary top_k inclusion labels over valid items."""
    gen = torch.Generator(device=scores.device).manual_seed(seed)
    marg = marginal_rank_probs(
        scores, top_k=top_k, n_samples=n_samples, item_mask=item_mask, generator=gen
    )
    incl_probs = marg.sum(dim=-1).cpu().to(torch.float64)

    targets = torch.zeros_like(incl_probs)
    ranks_cpu = rankings[:, :top_k].cpu()
    for b in range(ranks_cpu.shape[0]):
        for r in range(top_k):
            idx = int(ranks_cpu[b, r].item())
            if idx >= 0:
                targets[b, idx] = 1.0

    mask_cpu = item_mask.cpu()
    return incl_probs[mask_cpu].numpy(), targets[mask_cpu].numpy()


def compute_ece_and_brier(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 12,
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Compute Expected Calibration Error (ECE), Brier score, and reliability bin summaries."""
    brier = float(np.mean((probs - labels) ** 2))
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(probs, bin_edges, right=True) - 1, 0, n_bins - 1)
    # Put exact 0.0 into bin 0
    bin_ids[probs == 0.0] = 0

    ece = 0.0
    mean_preds: list[float] = []
    emp_rates: list[float] = []
    counts: list[int] = []
    n_total = float(len(probs))

    for b in range(n_bins):
        in_bin = bin_ids == b
        cnt = int(np.sum(in_bin))
        if cnt == 0:
            continue
        mp = float(np.mean(probs[in_bin]))
        er = float(np.mean(labels[in_bin]))
        ece += (cnt / n_total) * abs(mp - er)
        mean_preds.append(mp)
        emp_rates.append(er)
        counts.append(cnt)

    return (
        ece,
        brier,
        np.asarray(mean_preds),
        np.asarray(emp_rates),
        np.asarray(counts),
    )


def plot_reliability_panel(
    ax: plt.Axes,
    raw_probs: np.ndarray,
    cal_probs: np.ndarray,
    labels: np.ndarray,
    title: str,
    n_bins: int = 12,
) -> tuple[float, float, float, float]:
    """Plot raw vs. calibrated reliability diagram and return (ece_r, brier_r, ece_c, brier_c)."""
    ece_r, brier_r, mp_r, er_r, _ = compute_ece_and_brier(raw_probs, labels, n_bins=n_bins)
    ece_c, brier_c, mp_c, er_c, _ = compute_ece_and_brier(cal_probs, labels, n_bins=n_bins)

    max_val = float(
        max(
            mp_r.max(initial=0.5),
            mp_c.max(initial=0.5),
            er_r.max(initial=0.5),
            er_c.max(initial=0.5),
        )
    )
    upper = min(1.02, max(0.35, max_val * 1.08))

    ax.plot([0.0, upper], [0.0, upper], "k--", lw=1.2, alpha=0.7, label="Perfect ($y = x$)")
    ax.plot(
        mp_r,
        er_r,
        "o-",
        color="#d95f02",
        lw=1.8,
        ms=5,
        label=f"Raw (ECE={ece_r:.4f}, Brier={brier_r:.4f})",
    )
    ax.plot(
        mp_c,
        er_c,
        "s-",
        color="#1b9e77",
        lw=1.8,
        ms=5,
        label=f"Calibrated (ECE={ece_c:.4f}, Brier={brier_c:.4f})",
    )
    ax.set_xlim(0.0, upper)
    ax.set_ylim(0.0, upper)
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Empirical Rate")
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=8)
    return ece_r, brier_r, ece_c, brier_c


def run_diagnostics(output_path: Path) -> None:
    print("Simulating 4-way variable-length nonlinear Plackett-Luce dataset...")
    train_batch, _ = simulate_split(num_lists=3500, seed=401)
    val_batch, _ = simulate_split(num_lists=600, seed=402)
    cal_batch, _ = simulate_split(num_lists=1000, seed=403)
    test_batch, oracle_test_scores = simulate_split(num_lists=800, seed=404)

    torch.manual_seed(401)
    model = PlackettLuceModel(
        score_model=MLPScorer(
            input_dim=6, hidden_dims=(64, 32), dropout=0.0, layer_norm=False
        ),
        early_stopper=EarlyStopper(patience=18, min_delta=1e-4),
    )
    history = model.fit(
        train_batch,
        val_data=val_batch,
        lr=0.005,
        weight_decay=0.6,
        epochs=180,
        batch_size=128,
        top_k=3,
        seed=401,
    )

    cal_raw_scores = model.predict_scores(cal_batch)
    scaler = TemperatureScaler().fit(
        cal_raw_scores, cal_batch.rankings, item_mask=cal_batch.item_mask, top_k=3
    )
    tau_hat = scaler.temperature_

    raw_test_scores = model.predict_scores(test_batch)
    cal_test_scores = scaler.transform(raw_test_scores)

    # Top-3 and stage-wise NLLs
    nll_raw = float(
        plackett_luce_nll(
            raw_test_scores, test_batch.rankings, item_mask=test_batch.item_mask, top_k=3
        ).item()
    )
    nll_cal = float(
        plackett_luce_nll(
            cal_test_scores, test_batch.rankings, item_mask=test_batch.item_mask, top_k=3
        ).item()
    )
    nll_oracle = float(
        plackett_luce_nll(
            oracle_test_scores, test_batch.rankings, item_mask=test_batch.item_mask, top_k=3
        ).item()
    )

    stages_raw = stage_conditional_nlls(
        raw_test_scores, test_batch.rankings, test_batch.item_mask, top_k=3
    )
    stages_cal = stage_conditional_nlls(
        cal_test_scores, test_batch.rankings, test_batch.item_mask, top_k=3
    )
    stages_oracle = stage_conditional_nlls(
        oracle_test_scores, test_batch.rankings, test_batch.item_mask, top_k=3
    )

    exact_raw, recall_raw = ranking_accuracy_metrics(
        raw_test_scores, test_batch.rankings, test_batch.item_mask, top_k=3
    )
    exact_cal, recall_cal = ranking_accuracy_metrics(
        cal_test_scores, test_batch.rankings, test_batch.item_mask, top_k=3
    )
    exact_ora, recall_ora = ranking_accuracy_metrics(
        oracle_test_scores, test_batch.rankings, test_batch.item_mask, top_k=3
    )

    # Centered utilities & slopes
    s_true_c = group_center_scores(oracle_test_scores, test_batch.item_mask)
    s_raw_c = group_center_scores(raw_test_scores, test_batch.item_mask)
    s_cal_c = group_center_scores(cal_test_scores, test_batch.item_mask)

    denom = float(np.sum(s_true_c**2))
    slope_raw = float(np.sum(s_true_c * s_raw_c) / denom)
    slope_cal = float(np.sum(s_true_c * s_cal_c) / denom)
    corr_cal = float(np.corrcoef(s_true_c, s_cal_c)[0, 1])

    # Calibration probability pairs across 3 probability types
    win_raw_p, win_y = collect_win_calibration_pairs(
        raw_test_scores, test_batch.rankings, test_batch.item_mask
    )
    win_cal_p, _ = collect_win_calibration_pairs(
        cal_test_scores, test_batch.rankings, test_batch.item_mask
    )

    cond_raw_p, cond_y = collect_pooled_stage_calibration_pairs(
        raw_test_scores, test_batch.rankings, test_batch.item_mask, top_k=3
    )
    cond_cal_p, _ = collect_pooled_stage_calibration_pairs(
        cal_test_scores, test_batch.rankings, test_batch.item_mask, top_k=3
    )

    incl_raw_p, incl_y = collect_topk_inclusion_calibration_pairs(
        raw_test_scores, test_batch.rankings, test_batch.item_mask, top_k=3
    )
    incl_cal_p, _ = collect_topk_inclusion_calibration_pairs(
        cal_test_scores, test_batch.rankings, test_batch.item_mask, top_k=3
    )

    # Build 2x3 diagnostic plot
    fig, axes = plt.subplots(2, 3, figsize=(17, 10.5), dpi=150)

    # Panel (0, 0): Loss vs. Epoch
    ax0 = axes[0, 0]
    epochs_ran = np.arange(1, len(history.train_losses) + 1)
    ax0.plot(epochs_ran, history.train_losses, label="Train Top-3 NLL", color="#377eb8", lw=1.8)
    ax0.plot(epochs_ran, history.val_losses, label="Val Top-3 NLL", color="#e41a1c", lw=1.8)
    ax0.axhline(
        nll_oracle,
        color="#222222",
        ls="--",
        lw=1.3,
        label=f"Bayes-Oracle Test NLL ({nll_oracle:.3f})",
    )
    ax0.axvline(
        history.best_epoch,
        color="#4daf4a",
        ls=":",
        lw=1.5,
        label=f"Best Val Epoch ({history.best_epoch})",
    )
    ax0.set_xlabel("Epoch")
    ax0.set_ylabel("Top-3 Plackett-Luce NLL")
    ax0.set_title("1. Learning Curves vs. Epoch", fontsize=10.5, fontweight="bold")
    ax0.grid(True, alpha=0.25)
    ax0.legend(fontsize=8.5)

    # Panel (0, 1): Within-Group Centered Score Scatter
    ax1 = axes[0, 1]
    rng = np.random.default_rng(0)
    sample_idx = rng.choice(len(s_true_c), size=min(1500, len(s_true_c)), replace=False)
    x_grid = np.linspace(float(np.percentile(s_true_c, 1)), float(np.percentile(s_true_c, 99)), 100)
    ax1.scatter(
        s_true_c[sample_idx],
        s_raw_c[sample_idx],
        s=10,
        alpha=0.25,
        color="#d95f02",
        label=f"Raw (slope={slope_raw:.3f})",
    )
    ax1.scatter(
        s_true_c[sample_idx],
        s_cal_c[sample_idx],
        s=10,
        alpha=0.25,
        color="#1b9e77",
        label=f"Calibrated (slope={slope_cal:.3f}, r={corr_cal:.3f})",
    )
    ax1.plot(x_grid, x_grid, "k--", lw=1.3, label="Ideal ($\\tilde{s} = s^*$)")
    ax1.plot(x_grid, slope_raw * x_grid, color="#d95f02", lw=1.8)
    ax1.plot(x_grid, slope_cal * x_grid, color="#1b9e77", lw=1.8)
    ax1.set_xlabel("True Within-Group Centered Utility $s^*$")
    ax1.set_ylabel("Predicted Centered Logit $\\tilde{s}$")
    ax1.set_title(
        f"2. Centered Utility Recovery ($\\hat{{\\tau}} = {tau_hat:.3f}$)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8)

    # Panel (0, 2): Stage-Wise Conditional NLL Breakdown
    ax2 = axes[0, 2]
    stage_x = np.arange(3)
    width = 0.25
    ax2.bar(stage_x - width, stages_raw, width=width, color="#d95f02", label="Raw")
    ax2.bar(stage_x, stages_cal, width=width, color="#1b9e77", label="Calibrated")
    ax2.bar(stage_x + width, stages_oracle, width=width, color="#7570b3", label="Bayes-Oracle")
    ax2.set_xticks(stage_x)
    ax2.set_xticklabels(["Stage 1 (1st)", "Stage 2 (2nd)", "Stage 3 (3rd)"])
    ax2.set_ylabel("Conditional Stage NLL")
    ax2.set_title("3. Stage-Wise Conditional NLL ($k = 1, 2, 3$)", fontsize=10.5, fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(fontsize=8.5)

    # Panels (1, 0..2): Three Reliability Diagrams
    ece_win_r, brier_win_r, ece_win_c, brier_win_c = plot_reliability_panel(
        axes[1, 0],
        win_raw_p,
        win_cal_p,
        win_y,
        "4. Reliability — 1st-Place Win $P(\\pi_1 = i)$",
    )
    ece_cnd_r, brier_cnd_r, ece_cnd_c, brier_cnd_c = plot_reliability_panel(
        axes[1, 1],
        cond_raw_p,
        cond_cal_p,
        cond_y,
        "5. Reliability - Pooled Conditional Stages 1-3",
    )
    ece_inc_r, brier_inc_r, ece_inc_c, brier_inc_c = plot_reliability_panel(
        axes[1, 2],
        incl_raw_p,
        incl_cal_p,
        incl_y,
        "6. Reliability — Top-3 Inclusion $P(i \\in \\mathrm{Top\\text{-}3})$",
    )

    fig.suptitle(
        "Plackett-Luce Non-Linear MLP & Temperature Calibration Diagnostics (Test Split)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.965))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)

    print("\n=== Plackett-Luce Calibration Diagnostic Summary (Test Split) ===")
    print(
        f"Best Val Epoch: {history.best_epoch}/{len(history.train_losses)} "
        f"(stopped_early={history.stopped_early}) | Fitted Temperature tau_hat = {tau_hat:.4f}"
    )
    print(
        f"Centered Utility Correlation r = {corr_cal:.4f} | "
        f"OLS Slope: Raw = {slope_raw:.4f} -> Calibrated = {slope_cal:.4f}"
    )
    print("-" * 74)
    print(f"{'Metric':<34} | {'Raw':>11} | {'Calibrated':>11} | {'Oracle':>11}")
    print("-" * 74)
    print(f"{'Top-3 NLL':<34} | {nll_raw:>11.4f} | {nll_cal:>11.4f} | {nll_oracle:>11.4f}")
    for idx in range(3):
        label = f"  Stage {idx + 1} Conditional NLL"
        print(
            f"{label:<34} | {stages_raw[idx]:>11.4f} | "
            f"{stages_cal[idx]:>11.4f} | {stages_oracle[idx]:>11.4f}"
        )
    print(
        f"{'Exact Top-3 Accuracy':<34} | {exact_raw:>11.4f} | "
        f"{exact_cal:>11.4f} | {exact_ora:>11.4f}"
    )
    print(
        f"{'Set Recall@3':<34} | {recall_raw:>11.4f} | "
        f"{recall_cal:>11.4f} | {recall_ora:>11.4f}"
    )
    print(f"{'ECE (1st-Place Win)':<34} | {ece_win_r:>11.4f} | {ece_win_c:>11.4f} | {'--':>11}")
    print(
        f"{'Brier Score (1st-Place Win)':<34} | {brier_win_r:>11.4f} | "
        f"{brier_win_c:>11.4f} | {'--':>11}"
    )
    print(
        f"{'ECE (Cond. Stages 1-3)':<34} | {ece_cnd_r:>11.4f} | {ece_cnd_c:>11.4f} | {'--':>11}"
    )
    print(
        f"{'Brier Score (Cond. Stages 1-3)':<34} | {brier_cnd_r:>11.4f} | "
        f"{brier_cnd_c:>11.4f} | {'--':>11}"
    )
    print(
        f"{'ECE (Top-3 Inclusion)':<34} | {ece_inc_r:>11.4f} | {ece_inc_c:>11.4f} | {'--':>11}"
    )
    print(
        f"{'Brier Score (Top-3 Inclusion)':<34} | {brier_inc_r:>11.4f} | "
        f"{brier_inc_c:>11.4f} | {'--':>11}"
    )
    print("-" * 74)
    print(f"Saved diagnostic figure to: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("pl_diagnostics.png"),
        help="Output path for the 2x3 diagnostic PNG figure.",
    )
    args = parser.parse_args()
    run_diagnostics(args.output)


if __name__ == "__main__":
    main()
