# Progress

## State (final hardening iteration)

The gym was redesigned after the red-team audit (REDTEAM.md); details and evidence are in HARDENING.md.

- **Hidden test:** `eval/test/world.py` generates hidden slides in memory; the public artifact `data/ticon_benchmark.npz` is committed.
- **Contract:** submissions are TorchScript contextualizers (`outputs/<method>/contextualizer.pt`). Both evaluators run them in full-slide and isolated mode, with a fresh instance per view and mode, count parameters themselves, and score failures as worst values.
- **Method:** scaled TICON / OFMM in `method/` with the paper's steps:
  - encoder-specific MLP projectors;
  - a 6-block shared encoder with 2D ALiBi;
  - a 1-block cross-attention decoder;
  - 75% masking and 25% partial prediction;
  - a random input view per iteration;
  - the multi-target cosine loss;
  - train on 8×8 crops, test on whole 16×16 slides.
- **Scale:** D = 96, 12 heads, 50k iterations × batch 256, about 13 min on one GPU per model.

## Results (hidden test, weighted macro-F1; per view H / UNI2 / CONCH)

| method | weighted | per view |
|---|---|---|
| `ticon` (reference) | 63.21 | 67.58 / 63.02 / 58.92 |
| `ticon_single_target` (Table 7 ablation) | 59.03 | 64.71 / 58.11 / 54.11 |
| `neighborhood_mean_3x3` (fixed rule) | 57.13 | 60.44 / 59.38 / 51.46 |
| `tile_encoder_only` | 48.92 | 53.34 / 49.54 / 43.74 |

- **Seeds:** 63.21 / 62.68 / 63.04 (SD 0.27).
- **Context:** isolated TICON scores 48.36, so full context adds +14.9.
- **Better variants:** a two-seed ensemble and 12×12 pretraining crops both score +0.67 / +0.66 over the reference (paired 95% CI excludes 0).
- **Fixed rules:** all score at least 5.2 below the reference.

## Remaining / issues

- A label-trained probe (70.0) and a rule built from the hidden generator's parameters (69.1) beat the reference. Both are out of scope (DIRECTION.md, CONSTRAINTS.md) and documented in HARDENING.md.
- TICON_iso does not beat the raw embedding (paper Table 1 claim not reproduced).
- Slide-level tasks (Patho-Bench), HEST and adaptation to unseen encoders are not reproduced.
- `README.md` and `manifest.json` are masked by the sandbox and were not updated.

## Deviations from the paper

- **Data:** synthetic slide grids with three synthetic tile-encoder views instead of TCGA + H-optimus-1 / UNI2-h / CONCHv1.5.
- **Model and budget:** D = 96 instead of 1536; 50k × 256 instead of 100k × 1024 crops. The longer schedule gives no further gain at this scale.
- **Crop size:** 8×8 crops of 16×16 slides instead of 16×16 crops of whole WSIs.
- **Unstated by the paper:** cosine decay after warmup, and the head count.
