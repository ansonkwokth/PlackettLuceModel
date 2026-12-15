# `plackett-luce` Documentation

See the repository [README](../README.md) for installation instructions, mathematical formulation, and examples covering:

- **`plackett_luce.functional`**: `plackett_luce_nll`, `win_probs`, `ordered_subset_prob`, `unordered_subset_prob`, `subset_in_top_k_prob`, `marginal_rank_probs`, `sample_rankings`.
- **`plackett_luce.model`**: `PlackettLuceModel` and `TrainingHistory`.
- **`plackett_luce.backbones`**: `LinearScorer`, `MLPScorer`, `SetContextScorer`.
- **`plackett_luce.calibration`**: `TemperatureScaler`.
- **`plackett_luce.data`**: `RankedBatch`, `pad_ranking_groups`, `ranks_to_permutation`, `from_dataframe`.
