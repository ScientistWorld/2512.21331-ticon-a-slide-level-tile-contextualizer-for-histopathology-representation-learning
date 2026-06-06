# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-06 00:00] - method_runs
- Continuation audit reset the active milestone one level below the previous claim.
- Local code audit found a faithful scaled TICON/OFMM implementation and independent evaluator, but standalone evaluation needs the container Python environment because login Python lacks NumPy.
- Prepared a CPU test job to verify `scripts/evaluate.sh` and `validate.py --compare` inside the captured container before restoring `core_claim`.

### [2026-06-06 00:00] - method_runs
- CPU audit job `b989339f-318` succeeded and verified standalone evaluation inside the container.
- The job exposed that the audit-only scoring path omitted `ticon_ind_contextual`, which is listed as an ablation target.
- Updated `scripts/run.sh` and `scripts/reproduce.sh` so complete scoring includes both the main TICON results and the single-target TICON_ind ablation.

### [2026-06-06 12:40] - core_claim
- CPU rescore job `4bfadffe-ed5` succeeded and reran the fixed scoring path inside the container.
- `scoring/scores.json` now covers every target experiment with `tile_encoder_only`, `ticon_isolated`, `ticon_contextual`, and `ticon_ind_contextual`.
- `python validate.py --compare` passed, restoring the milestone to `core_claim`.

### [2026-06-06 00:00] - core_claim
- Validated the scaled TICON/OFMM implementation end to end with `python validate.py --compare`.
- Final fixed-evaluator scores support the core claim on the H-optimus-style synthetic encoder view: full-context TICON reaches 55.91 macro-F1 versus 55.12 for the fixed tile-encoder baseline and 54.43 for isolated TICON.
- The method preserves the paper's computational steps at reduced scale: multi-view masked feature modeling, encoder-specific projectors, shared contextual transformer, cross-decoder, partial prediction, and multi-target cosine reconstruction.

### [2026-06-06 13:15] - core_claim
- Added proportional learning-rate warmup and exposed masking, prediction, attention-head, and decoder-depth controls in the scaled trainer.
- Replaced the audit-only compute entry point with a real `scripts/run.sh` that regenerates the omni TICON and TICON_ind artifacts before evaluation.
- Kept the reported milestone at `core_claim`; no higher milestone is claimed from this packaging/fidelity iteration alone.

### [2026-06-06 13:55] - core_claim
- Final verification confirmed method/problem separation, reusable evaluation, scoring structure, train/test split checks, and paper reference values.
- `python validate.py --compare` passes, including import-separation and train/test-slice checks.
- The workspace remains a minimum scaled synthetic reproduction: the H-optimus-style view supports the core claim, while the other two scored views are documented as incomplete for higher milestones.

## Stop Justification
- Final verification completed at milestone `core_claim`; the gym is usable with documented synthetic-data and partial multi-view limitations.
