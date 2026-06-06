# Research Direction

## Research Problem

This benchmark studies dense tile representation learning for slide-like grids. The central question is whether a reusable representation model can improve local tile predictions by incorporating neighboring and slide-level context from fixed tile embeddings.

## Core Contribution

The paper's contribution is a contextual tile-embedding stage trained without tile labels, then reused for downstream local classification. Future work should improve this kind of contextual representation learning: how fixed tile embeddings are combined across a spatial grid, how masked or self-supervised objectives teach context, and how the resulting tile embeddings support downstream local decisions.

## Approach Scope

Scientist agents should stay within the family of tile-embedding contextualizers. Valid work includes changing the self-supervised objective, mask sampling, positional encoding, projector design, contextualizer architecture, optimization schedule, or how multiple synthetic tile-encoder views are aligned. Methods may also improve the downstream probe protocol only if the same protocol is applied fairly to all compared embedding variants.

The method must still operate over fixed per-tile embeddings and produce one output embedding per tile. It should preserve the distinction between full-context inference and isolated-tile inference so the contextual contribution remains measurable.

## Out of Bounds

- Replacing the task with end-to-end image classification or direct label prediction from raw synthetic generation variables.
- Training a supervised model that bypasses self-supervised tile contextualization and maps base features directly to labels as the main contribution.
- Increasing the data volume, feature richness, parameter budget, or embedding dimension beyond the fixed benchmark constraints.
- Using test labels, oracle neighborhood labels, or synthetic-generation metadata that would not be available to a representation learner.
- Reporting only aggregate slide labels or only isolated-tile performance, since the benchmark is about local tile embeddings with context.
