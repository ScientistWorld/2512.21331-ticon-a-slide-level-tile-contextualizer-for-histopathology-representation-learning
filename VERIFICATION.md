# Verification Report

## Initial Assessment

The workspace claimed milestone `core_claim`. That claim is justified: the reproduced method implements the paper's contextual tile-embedding procedure at reduced scale, exports method artifacts, and the evaluator scores those artifacts without importing from `method/`.

The gym is usable, but it is a minimum reproduction. The benchmark uses a synthetic slide-grid substitute, and the core claim is supported most clearly on the H-optimus-style encoder view. The other reproduced encoder views remain useful scored surfaces, but they do not justify a higher milestone.

## Issues Found

- Minor: several gym-facing documents leaked method-specific training details, especially in `scoring/EXPERIMENTS.md`, `scoring/TARGETS.md`, `scoring/CONSTRAINTS.md`, `scoring/DIRECTION.md`, and `briefing/problem.md`.
- Minor: the data generator docstring named the paper method directly, which was unnecessary in a method-agnostic data asset.
- Minor: `scores_train.json` and `scores_test.json` included train/test diagnostic metrics that were not declared in `scoring/reference.json`, causing `python validate.py --compare` to fail even though those diagnostics were not part of the ranking objective.
- Limitation: the evaluation is synthetic and scaled down from the paper's full pathology data. This is documented and does not invalidate `core_claim`, but it limits confidence beyond the core claim.

## Fixes Applied

- Reworded method-agnostic and high-level scoring documents to describe the benchmark problem, constraints, and ablations without exposing internal architecture, loss details, or implementation tricks.
- Reworded `briefing/problem.md` so the success criteria describe parameter and embedding-size constraints without naming a fixed architecture.
- Reworded the synthetic data module docstring to describe the problem asset rather than the paper method.
- Added zero-weight `balanced_accuracy` and `worst_class_recall` metric declarations to `scoring/reference.json` for train/test split diagnostics. The ranked gym objective remains macro-F1 with the parameter-count constraint.
- Left unrelated dirty system files untouched.

## Final Judgment

This workspace is ready to serve as a research gym for the reproduced core claim. Improve-mode agents can use the included method, outputs, and scoring files. From-scratch agents can use the problem definition, data, and evaluator without needing access to method internals.

- Milestone: core_claim
- Ready for gym use: partial
- Confidence: medium
- Key limitation: synthetic scaled benchmark; the core contextualization claim is supported on one encoder view, while broader multi-view results remain incomplete.
