# Train/Test Evaluation Design Notes

## Checked

- Confirmed `scripts/evaluate_train.sh` invokes `eval/train/evaluate_embeddings.py` and writes `scoring/scores_train.json`.
- Confirmed `scripts/evaluate_test.sh` invokes `eval/test/evaluate_embeddings.py`, writes `scoring/scores_test.json`, and requires all methods from `scoring/scores_train.json`.
- Confirmed both split evaluators read exported `.npz` artifacts from `outputs/` or an explicit `--input`; neither imports from `method/` or regenerates the method.
- Checked for train/test cross-imports and paper-agreement metric names. No forbidden imports or paper-fit metrics were found.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` are absent.
- Ran `bash -n` on both split scripts. `jq` was unavailable, so `python -m json.tool scoring/reference.json` was used only to validate JSON syntax.

## Changed

- Added `balanced_accuracy` to both train and test split evaluators. This scores mean per-class recall from the same k-NN predictions as macro-F1, making majority-class shortcuts more visible.
- Added `worst_class_recall` to both train and test split evaluators. This penalizes methods that collapse on one difficult tissue class while preserving acceptable aggregate F1.
- Added the two new metrics to every existing experiment in `scoring/reference.json` with nonzero coefficients.
- Added required `description` fields for all nonzero-coefficient metrics in `scoring/reference.json`, including the existing `f1_macro` and `contextualizer_params_M` entries.
- Removed wording in split evaluator docstrings that unnecessarily described the test slice shape from the train-side file.

## Runtime Concerns For The Runner Iteration

- The new class-level metrics depend on each split containing examples from every class. If a class is missing from either evaluation half, `worst_class_recall` will become intentionally harsh; the runner should inspect emitted scores for saturation at 0 on this metric.
- The held-out split is still a sample split over the synthetic benchmark test slides. It now triangulates the same predictions with three benefit metrics, but it is not an OOD-domain split.
- `evaluate_test.sh` requires `scoring/scores_train.json` by default so final held-out evaluation checks the same method entries. If the runner invokes test directly without a prior train score file, it should pass `TRAIN_SCORES` or run the train slice first.
