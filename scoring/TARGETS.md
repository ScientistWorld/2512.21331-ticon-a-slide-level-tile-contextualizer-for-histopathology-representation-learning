# Evaluation Targets

## Primary: tile classification with slide context, per tile-encoder view

Tests whether contextualized tile embeddings improve local tile classification over the same fixed, non-contextual tile embeddings. The three experiments mirror the paper's CATCH rows (Table 1) for H-optimus-1, UNI2-h and CONCHv1.5, on three synthetic tile-encoder views.

- **Experiments**: `catch_hoptimus_tile_classification` (view 0, weight 0.34), `catch_uni2_tile_classification` (view 1, 0.33), `catch_conch_tile_classification` (view 2, 0.33).
- **Benefit metric**: `f1_macro`, the full-context macro-F1 of the fixed k-NN probe on [fixed embedding, submitted embedding]. Higher is better; coefficient 1.0.
- **Constraint metric**: `f1_macro_isolated`, the same probe with the module run on isolated tiles. Higher is better; coefficient 0.25. The paper claims contextualization does not cost, and even helps, isolated-tile quality (Tables 1-2); a method that only works with context, or that degrades single tiles, is penalised here.
- **Hard constraints (failure = worst value everywhere)**: output dimension of at most 256, at most 5M parameters + buffers (counted by the evaluator), finite outputs, and a working module for every view in both modes.
- **Diagnostics (coefficient 0)**: `balanced_accuracy`, `context_gain` (= `f1_macro - f1_macro_isolated`, the paper's TICON vs TICON_iso attribution) and `contextualizer_params_M`.
- **Reference rows**: `tile_encoder_only` (no context), `neighborhood_mean_3x3` (hand-written context rule), `ticon` (the reproduced paper method, the gym reference) and `ticon_single_target` (the paper's single-target pretraining ablation, Appendix Table 7).
- **How to run**: export `outputs/<method>/contextualizer.pt`, then `bash scripts/evaluate_train.sh` (visible dev slice, `scoring/scores_train.json`). The hidden test is `bash scripts/evaluate_test.sh` (`scoring/scores_test.json`).

Every experiment listed here appears in `scoring/reference.json` and is written by both evaluators for every method.
