# Research Direction

## Research Problem

Dense tile representation learning for slide-like grids: can a reusable model, trained without labels, turn fixed per-tile embeddings from different tile encoders into embeddings that support better local tile decisions by using neighbouring and slide-level context?

## Core Contribution

The paper's contribution is a contextual tile-embedding stage that is learned without tile labels, shared across tile encoders, and reused for downstream local classification. Future work should improve this kind of contextual representation learning. Open questions include:

- how fixed tile embeddings are combined across the grid and the slide;
- which self-supervised signal teaches useful context;
- how heterogeneous encoder views are unified;
- how training scale, model capacity and train-short-test-long inference interact.

## Approach Scope

Stay within label-free tile-embedding contextualizers. In scope: changing the self-supervised objective, the architecture of the contextualizer, the spatial or slide-level context model, the optimisation schedule, how the three views are combined during training, and fixed or learned non-neural context operators, as long as they are learned without labels and exported in the module format. The module must produce one embedding per tile, work on whole slides and on isolated tiles, and handle all three views.

## Out of Bounds

- Training on tile labels: supervised or semi-supervised heads, label-derived prototypes, or pseudo-labels from a label-trained model, exported as the "embedding".
- Reconstructing or simulating the benchmark's data-generating process to create extra labelled data or hand-coded likelihoods.
- Exceeding the parameter or output-dimension budget, or smuggling information into the module from outside its inputs.
- Editing `eval/`, the probe, or the score files.
