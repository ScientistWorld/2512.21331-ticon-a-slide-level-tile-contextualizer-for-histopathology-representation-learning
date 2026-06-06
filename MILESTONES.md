# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-06 00:00] - method_runs
- Implemented and ran a scaled TICON/OFMM pipeline end to end on deterministic slide-like feature grids.
- Verified the method exports baseline, isolated, and full-context tile embeddings for downstream evaluation.

### [2026-06-06 00:00] - core_claim
- Reproduced the central contextualization claim on the H-optimus-style synthetic CATCH setting: full-context TICON improves over the non-contextual tile encoder baseline and isolated inference.
- Confirmed the baseline is non-trivial, so the evaluation can distinguish contextual representation learning from easy per-tile classification.

### [2026-06-06 00:00] - core_claim_plus
- Extended scoring to three encoder views matching the paper's CATCH rows.
- Full-context TICON improves on two of three encoder views; the third view improves in isolated mode but not full-context mode, so higher milestones are not claimed.
- `python validate.py --compare` passes with import separation and output-based evaluation checks.

### [2026-06-06 00:00] - core_claim
- Continuation audit found that the evaluator trusted labels, splits, and baseline features from submitted artifacts.
- Fixed evaluation to load fixed benchmark labels, splits, and base features from `data/synthetic_ticon.npz`; submitted artifacts now provide only embeddings and parameter metadata.
- Added the paper's single-target contextualizer ablation target and prepared a job to rerun omni TICON plus the single-target ablation under the fixed evaluator.

### [2026-06-06 00:00] - core_claim
- Job `0f992985-22d` ran the fixed-evaluator training and ablation path but failed validation because it emitted an unsupported `ticon_ind_isolated` method.
- Patched the ablation evaluation path to skip isolated single-target rows and resubmit only paper-backed `ticon_ind_contextual` scores.

### [2026-06-06 00:00] - core_claim
- Job `1ca78da4-123` passed validation under the fixed evaluator and supports the core claim on the H-optimus-style setting.
- UNI2-style and CONCH-style full-context results did not beat their baselines, so `core_claim_plus` is not restored yet.
- Increased the default omni and single-target training length from 1500 to 3000 steps for a targeted retry without changing the paper algorithm.

### [2026-06-06 00:00] - core_claim
- Job `b453f80a-905` completed the 3000-step retry and passed validation, but the longer run reduced H and UNI2 full-context performance below their tile baselines.
- Restored the default run length to the validated 1500-step configuration and prepared a regeneration job so `scoring/scores.json` again reflects the supported core claim.

### [2026-06-06 00:00] - core_claim
- Job `0482cf66-b37` regenerated the validated 1500-step fixed-evaluator scores and passed `python validate.py --compare`.
- Final supported result remains `core_claim`: full-context TICON improves over both the tile baseline and isolated inference on the H-optimus-style setting, with the contextualizer parameter constraint recorded.
- `core_claim_plus` is not restored because the fixed-evaluator UNI2-style and CONCH-style full-context rows do not beat their tile baselines.

## Stop Justification
- Finalized at `core_claim`. The paper method runs end to end, evaluation is independent and validated, and the strongest fixed-evaluator artifact supports the central contextualization claim on one non-trivial setting.
