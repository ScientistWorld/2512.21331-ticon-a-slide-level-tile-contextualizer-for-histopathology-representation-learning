# Evaluation Targets

## Primary: catch_tile_classification

Tests whether contextualized tile embeddings improve local tile classification on fixed slide-like grids where some tile labels require surrounding context.

- **Primary metric**: `f1_macro` (higher is better)
- **Constraint metric**: `contextualizer_params_M` (lower is better, subject to preserving classification quality)
- **Ablation comparison**: compare `ticon_contextual` against `ticon_isolated` inside the same experiment to confirm that full-grid context improves over a per-tile transformation.
- **How to run evaluation**: run the method or baseline to write exported embeddings, then run `scripts/evaluate.sh` to compute macro-F1 against the fixed synthetic test labels and write `scoring/scores.json`.

This target appears as `catch_tile_classification` in both `scoring/reference.json` and the generated `scoring/scores.json`.
