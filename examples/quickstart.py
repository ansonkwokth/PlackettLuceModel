"""Runnable quickstart demonstrating variable-length Plackett-Luce training and probabilities."""

from __future__ import annotations

from plackett_luce import (
    EarlyStopper,
    MLPScorer,
    PlackettLuceModel,
    TemperatureScaler,
    generate_synthetic_rankings,
)


def main() -> None:
    train_batch = generate_synthetic_rankings(
        num_samples=400, num_items=(6, 12), num_features=8, seed=100
    )
    val_batch = generate_synthetic_rankings(
        num_samples=100, num_items=(6, 12), num_features=8, seed=101
    )

    model = PlackettLuceModel(
        score_model=MLPScorer(input_dim=8, hidden_dims=(32, 16), dropout=0.05),
        early_stopper=EarlyStopper(patience=15, min_delta=1e-4),
    )

    history = model.fit(
        train_batch,
        val_data=val_batch,
        lr=1e-2,
        weight_decay=1e-4,
        epochs=150,
        batch_size=64,
        top_k=4,
        seed=42,
        verbose=True,
    )
    print(
        f"Finished at best epoch {history.best_epoch} "
        f"with validation top-4 NLL {history.best_loss:.4f}"
    )

    raw_val_scores = model.predict_scores(val_batch)
    calibrator = TemperatureScaler().fit(
        raw_val_scores, val_batch.rankings, item_mask=val_batch.item_mask, top_k=4
    )
    print(f"Fitted validation temperature: {calibrator.temperature_:.4f}")

    top3_pred = model.predict(val_batch, top_k=3)[0]
    p_exact = float(model.predict_ordered_prob(val_batch, top3_pred)[0].item())
    p_unordered = float(model.predict_unordered_prob(val_batch, top3_pred)[0].item())
    print(
        f"Sample 0 predicted top-3: {top3_pred} | "
        f"P(exact order)={p_exact:.4f} | P(any top-3 order)={p_unordered:.4f}"
    )


if __name__ == "__main__":
    main()
