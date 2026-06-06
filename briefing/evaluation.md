# Evaluation

## Metrics

The primary benefit metric is tile-level macro-F1 on the held-out synthetic test slides. Macro-F1 is used because the local labels can be imbalanced and the benchmark should reward performance across all classes, not only the majority tissue pattern.

Context is assessed by comparing three methods in the same experiment: fixed non-contextual features, an isolated-tile representation, and a full-context representation. The full-context result should be higher than both alternatives.

The resource constraint is `contextualizer_params_M`: trainable contextualizer parameters in millions. Lower is better under a fixed performance target.

## Baselines and Targets

The paper reports improvements from contextualized tile embeddings over non-contextual tile encoders on several tile-level pathology benchmarks:

- HEST-Bench gene expression prediction: H-optimus-1 improves from 0.422 PCC to 0.427 PCC with contextualized embeddings.
- CATCH tile classification: H-optimus-1 improves from 86.2 F1 to 87.6 F1, UNI2-h improves from 85.5 F1 to 86.9 F1, and CONCHv1.5 improves from 81.6 F1 to 84.9 F1 with contextualized embeddings.
- THUNDER tile classification without slide context: CONCHv1.5 improves from 78.7 F1 to 80.5 F1 in the original subset when passed through the isolated contextualizer.

The scaled synthetic benchmark should not copy these numbers as reproduction scores. Instead, it should preserve the same comparison logic: a non-contextual feature baseline, an isolated-tile transformation, and a full-context representation evaluated on the same downstream classifier protocol.

For the minimum core-claim reproduction, the expected target is that the full-context model achieves higher macro-F1 than both the non-contextual baseline and the isolated-tile variant while staying within the fixed parameter and embedding-dimension limits. Additional progress is measured by repeating this comparison across all three fixed encoder views.

## Evaluation Protocol

Evaluation must be method-agnostic. The evaluator reads saved prediction artifacts from the method or baseline run, compares them to fixed labels in the synthetic test split, and writes `scoring/scores.json`. It must not import from `method/`, train the contextualizer, regenerate the dataset, or rerun the algorithm internally.

The synthetic data split should be fixed before training:

- Training slides are used for self-supervised representation learning and downstream classifier fitting.
- Validation slides are used only for hyperparameter selection such as k in k-NN or classifier regularization.
- Test slides are used once for final reporting.

All methods are compared using identical base tile features, labels, splits, classifier protocol, and preprocessing. If embeddings are normalized before training a probe, the same normalization must be applied to baseline, isolated, and contextual embeddings. Scores should report at least the baseline, isolated variant, and full-context model for the same experiment so the context-specific gain is visible.
