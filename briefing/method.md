# Paper's Method

## Key Contribution

TICON is a slide-level tile contextualizer for histopathology representation learning. It takes a grid or sequence of precomputed tile embeddings from an existing tile encoder and returns contextualized tile embeddings, so each tile representation can incorporate information from neighboring and slide-level tissue context.

The main contribution is Omni-Feature Masked Modeling (OFMM): a self-supervised pretraining objective that trains one shared contextualizer to process embeddings from multiple tile encoders and reconstruct masked tile features from all available encoders. This makes the contextualizer reusable across heterogeneous tile feature spaces rather than tied to a single foundation model.

## Approach

The architecture has encoder-specific input projectors, one shared transformer slide encoder, a cross-attention decoder, and encoder-specific output projectors.

For a slide tile grid `X`, each tile encoder `phi_i` produces non-contextual tile embeddings. The corresponding input projector maps those embeddings to a common dimension. The shared transformer encoder then processes visible tile embeddings with 2D relative positional bias, producing contextualized embeddings for the visible tiles.

During OFMM pretraining, one input tile encoder is randomly selected for each training instance. A random subset of tile embeddings is masked and discarded. The visible embeddings are projected and encoded. A learned mask token is repeated at sampled prediction locations, and a cross-decoder attends to the contextualized visible embeddings to predict the masked features. The model uses separate output heads to predict the masked embeddings from every tile encoder, not only the input encoder. The loss is the sum of cosine reconstruction losses across all target encoders.

The paper uses a train-short-test-long strategy. The contextualizer is pretrained on smaller square tile grids and can run on longer slide sequences at inference because the attention layers use ALiBi-style positional biases.

At inference, TICON can be used in two modes:

- Full-context mode: all tile embeddings from a slide or grid are processed together, so each output tile embedding can use neighboring context.
- Isolated mode: a single tile embedding is processed alone. This removes contextual information and tests whether the learned transformation alone improves tile features.

The paper also describes adapting to a new unseen tile encoder by freezing the shared encoder and decoder and training only new lightweight input/output projectors with a single-encoder masked reconstruction objective.

## Main Claims

Primary claim: contextualized tile embeddings improve local tile-level tasks compared with non-contextual tile embeddings from the same base encoder.

Constraint claim: the improvement is obtained by inserting a reusable contextualization stage over fixed tile embeddings, not by replacing the tile encoder with a much larger end-to-end model or using more downstream labels.

Attribution claim: full-context inference should outperform isolated-tile inference when slide/grid context is informative, showing that the gain is due to inter-tile contextualization rather than only a learned per-tile feature mapping.

Secondary claims from the full paper include improved slide-level representations when an aggregator is pretrained over contextualized tile embeddings, adaptation to unseen tile encoders by training only lightweight projectors, and stronger performance from omni multi-target pretraining than from separate single-encoder contextualizers.

## Paper Settings

The reported full-scale model uses 11,000 TCGA WSIs for pretraining, 16 by 16 tile-grid candidates, three tile encoders (H-optimus-1, UNI2-h, and CONCHv1.5), a 6-layer transformer encoder, a 1-layer cross-decoder, embedding dimension 1536, masking ratio 75%, prediction ratio 25%, AdamW, batch size 1024, and 100K training iterations.

The scaled synthetic reproduction should preserve the computational steps above while reducing feature dimensions, grid counts, model width/depth, and training iterations as needed. Scaling down is acceptable only if the method remains a masked contextual tile-embedding model with shared contextualization, full-context and isolated inference modes, and an independent downstream tile-classification evaluation.
