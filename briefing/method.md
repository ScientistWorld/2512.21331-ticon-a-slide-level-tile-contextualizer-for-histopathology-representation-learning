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

The full-scale model pretrains on 11,000 TCGA WSIs (195K candidate 16 x 16 tile grids) with three tile encoders (H-optimus-1, UNI2-h, CONCHv1.5). The slide encoder has 6 ViT blocks (D = 1536, MLP ratio 4, 170M parameters) with 2D ALiBi, and the cross-decoder is 1 block of cross-attention + MLP (28M). Input and output projectors are 2-layer MLPs. Masking ratio is 75% and prediction ratio 25%. Training uses AdamW (0.9, 0.95), learning rate 2e-4, weight decay 0.05, batch 1024, 10K warmup and 100K iterations. Inference runs on whole slides (train-short-test-long).

## Scaled reproduction in this gym (`method/`)

The gym keeps the paper's computational steps:

- encoder-specific MLP input and output projectors;
- a shared 6-block pre-norm ViT encoder with a final norm;
- 2D ALiBi on Euclidean tile distances in tile units, with per-head slopes 2^(-8h/H);
- a 1-block cross-attention decoder with learnable mask tokens;
- 75% masking and 25% partial prediction;
- a randomly sampled input view per iteration;
- a multi-target cosine loss summed over the three views;
- AdamW (0.9, 0.95) with lr 2e-4, weight decay 0.05 and 10% warmup;
- train-short-test-long: random 8 x 8 crops at training, whole 16 x 16 slides at inference.

It scales down the resources:

- D = 96 with 12 heads (head dimension 8; the paper does not state its head count);
- 50,000 iterations of batch 256 on 360 unlabelled synthetic slides (about 1/8 of the paper's 100K x 1024 crop budget), 10% linear warmup and cosine decay (the paper does not state its decay);
- about 0.86M parameters (0.71M in the exported contextualizer);
- training takes about 13 minutes on one GPU; it falls back to the CPU when no GPU is visible (roughly 30x slower).

At this scale the pretraining length matters a lot and saturates around 50k iterations (hidden-test weighted F1: 57.4 after 10k, 63.2 after 50k, 63.1 after 100k iterations).

The exported contextualizer is the input projectors plus the encoder. The single-target ablation (paper Appendix Table 7) is the same model trained to reconstruct only the input view.
