# Scientist Constraints

## Data

Use only `data/ticon_benchmark.npz`. Representation learning may use the tile embeddings of any public slide, but the labels of the `train`, `val` and `dev` slides are reserved for the fixed evaluation probe and for your own model selection. They must not be used to train the contextualizer, directly or through a supervised head, distillation or pseudo-labels. The reference trains only on the unlabelled `pretrain` slides; prefer that, since self-supervised training on `dev` embeddings makes your visible scores optimistic relative to the hidden test. Do not generate extra slides or labels by trying to reconstruct the data-generating process.

The question is whether a method learns better contextual representations from unlabelled slides, not whether it can turn the probe's labels into a classifier.

## Input Features

The module receives only the given tile embeddings of the view being scored, their grid coordinates and the view id. The evaluator enforces this. Do not hard-code information from outside these inputs into the module, such as label tables, prototypes fitted on labels, or memorised slides.

## Model Budget

At most 5,000,000 parameters plus buffers in the exported module, and output embeddings of at most 256 dimensions. Both are checked by the evaluator; exceeding either scores the run as failed. One module must handle all three views.

## Evaluation Protocol

Methods are scored only through `scripts/evaluate_train.sh` / `scripts/evaluate.sh` (visible) and `scripts/evaluate_test.sh` (hidden), which run the module themselves. The probe (k-NN on [fixed embedding, submitted embedding], k chosen on validation) is fixed. Do not edit `eval/`; the hidden test restores it.

## Context Attribution

Each module is scored with full-slide context and on isolated tiles. Isolated inference must not see other tiles: the evaluator feeds single tiles with zeroed coordinates in shuffled batches. A method that wins only through the isolated score is a better tile transform, not a better contextualizer, and the headline weight is on the full-context score.

## Compliance Checklist

- [ ] The contextualizer is trained without any tile labels.
- [ ] Only `data/ticon_benchmark.npz` is used; no extra generated slides or labels.
- [ ] One module handles all three views, uses only its inputs, and stays within 5M parameters and 256 output dimensions.
- [ ] Scores come from `scripts/evaluate_train.sh` / `scripts/evaluate_test.sh`; `eval/` is unmodified.
