# Progress

## What Works

- Audited the inherited workspace and found it was scaffold-only: no method code, no evaluation code, no real scoring files, and template documentation.
- Implemented a scaled but faithful TICON/OFMM reproduction: deterministic slide-like feature grids, encoder-specific projectors, shared transformer contextualizer with 2D ALiBi-style bias, random masking, partial prediction, cross-attention decoder, multi-target cosine reconstruction, full-context and isolated inference modes.
- Implemented independent evaluation in `eval/` that reads exported embeddings and computes tile-level macro-F1 with k-NN probing without importing `method/`.
- Added runnable scripts for data generation, method training/export, baseline export, evaluation, and end-to-end reproduction.
- `python validate.py --reference-only` passes.

## Results

- No reproduced scores yet. The next submitted job runs the full pipeline and writes `scoring/scores.json`.
- Paper reference target captured in `scoring/reference.json`: CATCH H-optimus-1 tile classification improves from 86.2 F1 to 87.6 F1 with full TICON context, with isolated TICON at 86.6 F1.

## Remaining

- Run the packaged pipeline in the compute environment.
- Inspect `scoring/scores.json`; if full-context TICON does not beat both non-contextual and isolated variants, adjust scale/training while preserving the paper algorithm.
- After successful results, update milestone to at least `core_claim` and run `python validate.py --compare`.

## Issues

- The original TCGA WSI pretraining corpus and feature extraction from H-optimus-1, UNI2-h, and CONCHv1.5 are too large and partly gated for this reproduction environment.
- Local login Python lacks NumPy, so full validation is deferred to the captured container setup rather than installing packages ad hoc on the login node.

## Deviations from Paper

- Data/resource scale: the paper uses 11,000 TCGA WSIs and precomputed embeddings from three pathology foundation models. This workspace uses deterministic synthetic slide-like grids with three parallel feature views. The substitute preserves the problem structure needed to test contextual tile representations while avoiding gated/large pathology assets.
- Model/training scale: the paper uses a 1536-dimensional, 6-layer encoder, 1-layer decoder, batch size 1024, and 100K iterations. This reproduction uses a smaller transformer width/depth and fewer iterations. The computational steps are preserved: encoder-specific input projectors, shared contextual encoder, masked visible-token encoding, partial prediction, cross-decoder, encoder-specific output projectors, and multi-target cosine reconstruction.
