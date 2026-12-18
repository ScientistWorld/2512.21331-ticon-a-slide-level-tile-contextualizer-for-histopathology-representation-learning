# Problem Definition

## Research Question

Whole-slide pathology images are cut into small tiles, and each tile is embedded independently by a frozen tile encoder. A tile is often ambiguous on its own: its correct tissue label can depend on the surrounding tissue, on structures elsewhere in the slide, or on slide-level properties shared by many tiles. The problem is to turn fixed, non-contextual tile embeddings into embeddings that make local tile classification more accurate by using slide context, with one reusable model that works for embeddings from several different tile encoders.

## The benchmark data

The gym uses a synthetic stand-in for pathology slides (`data/ticon_benchmark.npz`, loader in `data/benchmark.py`):

- Every slide is a 16 x 16 grid of tiles. Each tile is seen through three fixed "tile encoder" views of different dimensionality (32, 32 and 16 dims). They play the role of three different pathology foundation models.
- Every tile has one of six tissue labels (`dermis`, `epidermis`, `inflammation`, `necrosis`, `tumor_a`, `tumor_b`). Tissue forms spatial structures of different sizes and shapes. Several labels are hard or impossible to tell apart from one tile's embedding alone but can be resolved from context, and slides vary in ways that are not related to the labels.
- Splits:
  - `pretrain`: 360 unlabelled slides for representation learning.
  - `train` and `val`: 100 and 40 labelled slides used by the fixed evaluation probe.
  - `dev`: 120 labelled slides on which the visible evaluation reports scores.
- The hidden test uses fresh slides from the same distribution. They are not in the artifact and are generated only when the hidden test runs.

## What a solution produces

A solution is a contextualizer: a TorchScript module `outputs/<method>/contextualizer.pt` that maps one slide's tile embeddings from one view (plus tile grid positions and the view id) to one output embedding per tile. The evaluators run the module themselves, once with the whole slide visible and once with each tile alone. The exact contract is in `briefing/evaluation.md`.

## Why It Matters

Context-aware tile embeddings can reduce noisy local predictions without each downstream task having to learn contextual reasoning from scarce labels. A single contextualizer that works across tile encoders lets downstream users keep whichever tile encoder suits their task.

## Success Criteria

A successful solution:

- raises tile-level macro-F1 of the fixed probe above the same tile embeddings without context, on all three views;
- gets that gain from slide context: the full-slide output must beat the same module run on isolated tiles, and the isolated output should not be worse than the raw embedding;
- learns from unlabelled slides. Tile labels are reserved for the evaluation probe;
- stays within the fixed parameter and output-dimension budget, and uses only the given tile embeddings of the view being scored.
