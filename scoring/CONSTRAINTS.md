# Scientist Constraints

## Data

Use only the fixed synthetic slide-grid dataset generated for this workspace. The train, validation, and test splits must remain unchanged. No additional generated slides, external pathology datasets, external labels, or test-label feedback may be used to train or tune a submitted method.

The intent is to measure whether a method improves contextual tile representation learning on the same problem, not whether it can win by seeing more examples or a simpler data distribution.

## Input Features

All submitted methods must use the same provided base tile features for each synthetic tile-encoder view. Do not replace them with richer features, image pixels, handcrafted labels, oracle context variables, or features generated from the test labels.

The benchmark is about improving representations over fixed non-contextual tile embeddings. Changing the input feature source would make the comparison no longer test the paper's claim.

## Model Budget

The contextualizer must stay within the parameter and embedding-dimension limits declared in the implementation metadata. A scientist may change training losses, masking schedules, projector design, attention details, normalization, or optimization, but may not simply scale the contextualizer beyond the fixed budget or append a much larger external model.

Parameter count must include trainable input projectors, the shared contextualizer, decoder components used during training, output projectors, and any additional trainable modules that affect inference embeddings.

## Evaluation Protocol

Predictions must be produced on the fixed test split and scored only through `scripts/evaluate.sh`. The evaluator must receive saved predictions and metadata; it must not call method code to regenerate predictions or train a model. The same downstream classifier protocol must be used for baseline, isolated, and full-context embeddings.

## Context Attribution

Submissions must report both full-context and isolated-tile inference. A method that improves only in isolated mode may be a better tile feature transformer, but it does not satisfy the contextualization claim. The full-context result must be compared against the isolated result under identical classifier settings.

## Compliance Checklist

- [ ] Uses only the workspace's fixed synthetic train/validation/test splits.
- [ ] Does not train on test labels or use test labels for hyperparameter selection.
- [ ] Uses the provided base tile features and does not introduce richer external inputs.
- [ ] Reports full-context, isolated-tile, and non-contextual baseline scores.
- [ ] Keeps contextualizer parameter count and output embedding dimension within the benchmark budget.
- [ ] Scores predictions only through `scripts/evaluate.sh`.
