# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-06 00:00] - method_runs
- Continuation audit reset the active milestone one level below the previous claim.
- Local code audit found a faithful scaled TICON/OFMM implementation and independent evaluator, but standalone evaluation needs the container Python environment because login Python lacks NumPy.
- Prepared a CPU test job to verify `scripts/evaluate.sh` and `validate.py --compare` inside the captured container before restoring `core_claim`.

### [2026-06-06 00:00] - method_runs
- CPU audit job `b989339f-318` succeeded and verified standalone evaluation inside the container.
- The job exposed that the audit-only scoring path omitted `ticon_ind_contextual`, which is listed as an ablation target.
- Updated `scripts/run.sh` and `scripts/reproduce.sh` so complete scoring includes both the main TICON results and the single-target TICON_ind ablation.

### [2026-06-06 00:00] - core_claim
- Validated the scaled TICON/OFMM implementation end to end with `python validate.py --compare`.
- Final fixed-evaluator scores support the core claim on the H-optimus-style synthetic encoder view: full-context TICON reaches 55.91 macro-F1 versus 55.12 for the fixed tile-encoder baseline and 54.43 for isolated TICON.
- The method preserves the paper's computational steps at reduced scale: multi-view masked feature modeling, encoder-specific projectors, shared contextual transformer, cross-decoder, partial prediction, and multi-target cosine reconstruction.

## Stop Justification
- Completed at milestone `core_claim`. The environment is packaged and validated; higher milestones are not claimed because two additional encoder views have mixed full-context results.
