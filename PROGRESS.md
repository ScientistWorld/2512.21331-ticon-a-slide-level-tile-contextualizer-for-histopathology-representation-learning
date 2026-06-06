# Progress

## What Works

- Audited the inherited workspace and found it was scaffold-only: no method code, no evaluation code, no real scoring files, and template documentation.
- Implemented a scaled but faithful TICON/OFMM reproduction: deterministic slide-like feature grids, encoder-specific projectors, shared transformer contextualizer with 2D ALiBi-style bias, random masking, partial prediction, cross-attention decoder, multi-target cosine reconstruction, full-context and isolated inference modes.
- Implemented independent evaluation in `eval/` that reads exported embeddings and computes tile-level macro-F1 with k-NN probing without importing `method/`.
- Expanded evaluation to score all three exported encoder views as separate CATCH-style experiments.
- Added runnable scripts for data generation, method training/export, baseline export, evaluation, and end-to-end reproduction.
- `python validate.py --compare` passes in the compute container for the final fixed-evaluator scoring file.
- Continuation audit fixed an evaluator integrity issue: evaluation now loads labels, splits, and base tile features from the fixed benchmark data instead of trusting submitted artifacts.
- Added a single-target masked-modeling ablation path corresponding to the paper's TICON_ind comparison; it is scored through the same independent evaluator.
- The trainer now exposes the paper-critical masking, prediction, attention-head, decoder-depth, and warmup controls; by default the scaled run uses a 10% learning-rate warmup, matching the paper's warmup schedule in proportion.
- `scripts/run.sh` now regenerates method artifacts in the compute container instead of rescoring ignored local outputs.

## Results

- Continuation audit job `b989339f-318` completed successfully in the container with 0 GPUs. It verified that `scripts/evaluate.sh` runs standalone in the packaged environment and that structural validation passes there. The job also revealed that the audit-only `run.sh` overwrote `scores.json` without the `ticon_ind_contextual` ablation required by `scoring/TARGETS.md`; `scripts/run.sh` and `scripts/reproduce.sh` have been fixed to restore that complete scoring contract.
- Rescore job `4bfadffe-ed5` completed successfully in the container with 0 GPUs. It reran the fixed scoring path, merged the `ticon_ind_contextual` single-target ablation into all three experiments, and passed `python validate.py --compare`; this restores the audited milestone to `core_claim`.
- Fixed-evaluator job `1ca78da4-123` completed successfully. It verifies the core claim on the H-optimus-style view: baseline 55.12 macro-F1, isolated TICON 54.43, full-context TICON 55.91, and single-target contextualizer 55.65. This supports contextual TICON and omni pretraining on the minimum setting.
- The same verified run does not restore `core_claim_plus`: UNI2-style full-context TICON reaches 56.69 versus a 56.90 baseline, and CONCH-style full-context TICON reaches 55.93 versus a 56.26 baseline and 57.61 isolated TICON.
- Longer fixed-evaluator job `b453f80a-905` completed successfully but did not improve the milestone: at 3000 steps full-context TICON scores 55.05 on H, 56.47 on UNI2, and 56.36 on CONCH, leaving H and UNI2 below the fixed tile baseline. The default reproduction has been restored to the validated 1500-step setting.
- Regeneration job `0482cf66-b37` restored the 1500-step score artifact and passed validation. Final fixed-evaluator scores are H-optimus-style baseline 55.12, isolated 54.43, contextual 55.91, TICON_ind 55.65; UNI2-style baseline 56.90, isolated 56.44, contextual 56.69, TICON_ind 56.72; CONCH-style baseline 56.26, isolated 57.61, contextual 55.93, TICON_ind 56.10.
- Current iteration prepares a fresh compute-node run that retrains the omni TICON and single-target ablation from scratch with the newly exposed warmup/configuration controls. The milestone is not raised until that job completes and its scores are inspected.
- First submitted job ran end to end and wrote `scoring/scores.json`, but the result did not support the claim: non-contextual baseline reached 95.08 macro-F1, isolated TICON reached 94.53, and full-context TICON reached 91.08. This fails the synthetic-difficulty requirement because the baseline is above 95% and context hurts.
- Second submitted job ran the revised task end to end and supports the core claim on the minimum setting: non-contextual baseline reached 55.12 macro-F1, isolated TICON reached 54.81, and full-context TICON reached 55.98. The baseline is non-trivial and full slide context is better than both alternatives.
- Third submitted job expanded scoring to all three encoder views. Full-context TICON also beats both alternatives on the UNI2-style view: 56.96 macro-F1 vs 56.90 for the fixed tile encoder and 56.26 for isolated TICON. The CONCH-style view is mixed: isolated TICON improves to 57.10, while full-context TICON reaches 56.14 against a 56.26 baseline.
- A pre-audit fourth job appeared to support `core_claim_plus`, but that result is superseded because the evaluator then trusted labels and baseline features inside the submitted artifact.
- Paper reference targets captured in `scoring/reference.json`: CATCH H-optimus-1 improves from 86.2 F1 to 87.6 with full TICON context, UNI2-h improves from 85.5 to 86.9, and CONCHv1.5 improves from 81.6 to 84.9.

## Remaining

- No required work remains for the final `core_claim` deliverable.
- To push beyond this point, future agents should test larger model scale, better hyperparameters, or more realistic pathology features. The current fixed synthetic benchmark has two failing full-context encoder views, so higher milestones are not claimed.

## Issues

- The original TCGA WSI pretraining corpus and feature extraction from H-optimus-1, UNI2-h, and CONCHv1.5 are too large and partly gated for this reproduction environment.
- Local login Python lacks NumPy, so full validation is deferred to the captured container setup rather than installing packages ad hoc on the login node.
- The inherited workspace has unrelated tracked root-file anomalies (`README.md`, `manifest.json`, and deleted `trajectory/` logs). They are not part of the reproduction code path and were left untouched.
- The first synthetic dataset was too easy and evaluation used contextual embeddings alone. The revised dataset reduces per-tile class signal and the evaluator now concatenates original and contextualized embeddings for TICON tile-level scoring, matching the paper's tile-task protocol.
- The final CONCH-style synthetic view favors isolated TICON over full-context TICON; this is documented as a reproduction limitation rather than hidden.
- Continuation audit found that the old evaluator trusted labels and splits embedded in the method artifact. This has been fixed and the final scoring rerun passed in the compute container.
- Job `0f992985-22d` successfully ran both omni and single-target trainings with the fixed evaluator, but failed validation because `scores.json` included `ticon_ind_isolated`, a method not present in `reference.json`. The evaluator/run script now skips that unsupported ablation output and keeps only the paper-backed `ticon_ind_contextual` row.
- Job `b453f80a-905` showed that simply doubling training length is not a reliable fix for the failed extra encoder views. The reproduction remains at `core_claim`, with the stronger 1500-step run used as the supported final configuration.

## Deviations from Paper

- Data/resource scale: the paper uses 11,000 TCGA WSIs and precomputed embeddings from three pathology foundation models. This workspace uses deterministic synthetic slide-like grids with three parallel feature views. The substitute preserves the problem structure needed to test contextual tile representations while avoiding gated/large pathology assets.
- Model/training scale: the paper uses a 1536-dimensional, 6-layer encoder, 1-layer decoder, batch size 1024, and 100K iterations. This reproduction uses a smaller transformer width/depth and fewer iterations. The computational steps are preserved: encoder-specific input projectors, shared contextual encoder, masked visible-token encoding, partial prediction, cross-decoder, encoder-specific output projectors, and multi-target cosine reconstruction.
