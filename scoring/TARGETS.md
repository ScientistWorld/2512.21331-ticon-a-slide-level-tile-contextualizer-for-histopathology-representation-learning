# Evaluation Targets

## Primary: CATCH Tile Classification Across Encoder Views

Tests whether contextualized tile embeddings improve local tile classification on fixed slide-like grids where some tile labels require surrounding context. The target is split into three experiments that mirror the paper's Table 1 CATCH rows for H-optimus-1, UNI2-h, and CONCHv1.5.

- **Experiments**: `catch_hoptimus_tile_classification`, `catch_uni2_tile_classification`, `catch_conch_tile_classification`
- **Primary metric**: `f1_macro` (higher is better)
- **Constraint metric**: `contextualizer_params_M` (lower is better, subject to preserving classification quality)
- **Ablation comparison**: compare `ticon_contextual` against `ticon_isolated` inside each experiment to confirm that full-grid context improves over a per-tile transformation.
- **Omni-pretraining comparison**: compare `ticon_contextual` against `ticon_ind_contextual`, the single-target masked-modeling ablation corresponding to the paper's TICON_ind rows.
- **How to run evaluation**: run the method or baseline to write exported embeddings, then run `scripts/evaluate.sh` to compute macro-F1 against the fixed synthetic test labels and write `scoring/scores.json`.

Every experiment listed here appears in `scoring/reference.json`; `scripts/evaluate.sh` writes the matching entries for every encoder view present in the submitted embedding artifact.
