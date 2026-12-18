# Experiment Overview

All three experiments ask the same question on a different fixed tile-encoder view: does a contextualizer, run over a slide's grid of tile embeddings, make each tile's embedding better for local classification than the embedding alone? Several tissue classes are confusable from one tile but can be resolved from neighbouring tissue, from other structures in the slide, or from properties that all tiles of a slide share. The slides also vary in ways unrelated to the labels.

In each experiment:

- the same frozen k-NN probe is applied to every method;
- the **full-context** score is the headline;
- the **isolated-tile** score of the same module checks that the gain comes from context and that the module does not degrade a tile when no context is available;
- two fixed reference rows are reported: the raw tile embedding and a hand-written 3 x 3 neighbourhood mean;
- scored slides are fresh hidden slides on the test side and public `dev` slides on the visible side.

## catch_hoptimus_tile_classification

The strongest view (view 0, 32 dims, least view noise). It measures how much context adds on top of a good tile encoder.

## catch_uni2_tile_classification

A second 32-dim view with more encoder-specific noise (view 1). It checks that one contextualizer helps a different feature space, not just one peculiar embedding.

## catch_conch_tile_classification

A lower-dimensional view (view 2, 16 dims) of the same tissue. Here the raw embedding is weakest, so context has the most to recover. Together the three rows test the "one contextualizer for any tile encoder" requirement under one probe, split and scoring rule.
