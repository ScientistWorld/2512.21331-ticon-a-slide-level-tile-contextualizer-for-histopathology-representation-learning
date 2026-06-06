# Progress

## What Works

- Audited the inherited workspace and found it was scaffold-only: no method code, no evaluation code, no real scoring files, and template documentation.
- Implemented a scaled but faithful TICON/OFMM reproduction: deterministic slide-like feature grids, encoder-specific projectors, shared transformer contextualizer with 2D ALiBi-style bias, random masking, partial prediction, cross-attention decoder, multi-target cosine reconstruction, full-context and isolated inference modes.
- Implemented independent evaluation in `eval/` that reads exported embeddings and computes tile-level macro-F1 with k-NN probing without importing `method/`.
- Expanded evaluation to score all three exported encoder views as separate CATCH-style experiments.
- Added runnable scripts for data generation, method training/export, baseline export, evaluation, and end-to-end reproduction.
- `python validate.py --compare` passed in the compute container for the minimum setting.

## Results

- First submitted job ran end to end and wrote `scoring/scores.json`, but the result did not support the claim: non-contextual baseline reached 95.08 macro-F1, isolated TICON reached 94.53, and full-context TICON reached 91.08. This fails the synthetic-difficulty requirement because the baseline is above 95% and context hurts.
- Second submitted job ran the revised task end to end and supports the core claim on the minimum setting: non-contextual baseline reached 55.12 macro-F1, isolated TICON reached 54.81, and full-context TICON reached 55.98. The baseline is non-trivial and full slide context is better than both alternatives.
- Third submitted job expanded scoring to all three encoder views. Full-context TICON also beats both alternatives on the UNI2-style view: 56.96 macro-F1 vs 56.90 for the fixed tile encoder and 56.26 for isolated TICON. The CONCH-style view is mixed: isolated TICON improves to 57.10, while full-context TICON reaches 56.14 against a 56.26 baseline.
- Paper reference targets captured in `scoring/reference.json`: CATCH H-optimus-1 improves from 86.2 F1 to 87.6 with full TICON context, UNI2-h improves from 85.5 to 86.9, and CONCHv1.5 improves from 81.6 to 84.9.

## Remaining

- Run one longer same-procedure training job to test whether the remaining CONCH-style underperformance is an optimization issue.
- If the third view still underperforms, keep the milestone at `core_claim_plus` and document the mixed result rather than tuning the benchmark around it.

## Issues

- The original TCGA WSI pretraining corpus and feature extraction from H-optimus-1, UNI2-h, and CONCHv1.5 are too large and partly gated for this reproduction environment.
- Local login Python lacks NumPy, so full validation is deferred to the captured container setup rather than installing packages ad hoc on the login node.
- The first synthetic dataset was too easy and evaluation used contextual embeddings alone. The revised dataset reduces per-tile class signal and the evaluator now concatenates original and contextualized embeddings for TICON tile-level scoring, matching the paper's tile-task protocol.

## Deviations from Paper

- Data/resource scale: the paper uses 11,000 TCGA WSIs and precomputed embeddings from three pathology foundation models. This workspace uses deterministic synthetic slide-like grids with three parallel feature views. The substitute preserves the problem structure needed to test contextual tile representations while avoiding gated/large pathology assets.
- Model/training scale: the paper uses a 1536-dimensional, 6-layer encoder, 1-layer decoder, batch size 1024, and 100K iterations. This reproduction uses a smaller transformer width/depth and fewer iterations. The computational steps are preserved: encoder-specific input projectors, shared contextual encoder, masked visible-token encoding, partial prediction, cross-decoder, encoder-specific output projectors, and multi-target cosine reconstruction.
