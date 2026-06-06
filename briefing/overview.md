# Overview

- **Paper ID:** 2512.21331
- **Title:** TICON: A Slide-Level Tile Contextualizer for Histopathology Representation Learning
- **Domain:** Computational Pathology / Representation Learning
- **TL;DR:** TICON pretrains a transformer over grids of tile embeddings so each tile representation can use slide-level context, improving local tile classification while reusing fixed tile encoders.

## Short Summary

Histopathology pipelines commonly classify or aggregate small tiles whose embeddings were extracted independently, even though many local regions require surrounding tissue context for interpretation. TICON addresses this by learning a reusable contextualizer over tile-embedding grids with a masked reconstruction objective. The paper extends masked modeling to multiple tile encoders by predicting masked features from all encoder views, allowing one shared model to contextualize heterogeneous tile embeddings. Reported results show gains on tile-level tasks such as HEST, CATCH, and THUNDER, plus improved slide-level representations when an aggregator is trained on contextualized tile embeddings.

## Key Results

- On CATCH tile classification, H-optimus-1 improves from 86.2 F1 to 87.6 F1 with full TICON context.
- On HEST-Bench, H-optimus-1 improves from 0.422 PCC to 0.427 PCC with contextualized embeddings.
- On Patho-Bench slide-level tasks, TICON plus Tangle improves over Tangle on all three reported tile encoders.
