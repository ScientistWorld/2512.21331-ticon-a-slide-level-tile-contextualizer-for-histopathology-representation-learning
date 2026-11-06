# TICON: A Slide-Level Tile Contextualizer for Histopathology Representation Learning

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2512.21331"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2512.21331-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2512.21331](https://arxiv.org/abs/2512.21331) |
|:---|:---|
| **Domain** | Computational Pathology / Representation Learning |
| **TL;DR** | TICON pretrains a transformer over grids of tile embeddings so each tile representation can use slide-level context, improving local tile classification while reusing fixed tile encoders. |

## Summary

Histopathology pipelines commonly classify or aggregate small tiles whose embeddings were extracted independently, even though many local regions require surrounding tissue context for interpretation. TICON addresses this by learning a reusable contextualizer over tile-embedding grids with a masked reconstruction objective. The paper extends masked modeling to multiple tile encoders by predicting masked features from all encoder views, allowing one shared model to contextualize heterogeneous tile embeddings. Reported results show gains on tile-level tasks such as HEST, CATCH, and THUNDER, plus improved slide-level representations when an aggregator is trained on contextualized tile embeddings.

## Problem

Large histopathology slides are usually broken into many small tiles because the full image is too large to process directly. A tile can be visually ambiguous when viewed in isolation: its correct label may depend on neighboring tissue patterns, slide-level structure, or the broader spatial arrangement around it. The benchmark problem is to learn tile embeddings that make local tile classification more accurate by using neighboring-tile context, while remaining reusable across different tile feature sources.

## The paper's method

TICON is a slide-level tile contextualizer for histopathology representation learning. It takes a grid or sequence of precomputed tile embeddings from an existing tile encoder and returns contextualized tile embeddings, so each tile representation can incorporate information from neighboring and slide-level tissue context.

The main contribution is Omni-Feature Masked Modeling (OFMM): a self-supervised pretraining objective that trains one shared contextualizer to process embeddings from multiple tile encoders and reconstruct masked tile features from all available encoders. This makes the contextualizer reusable across heterogeneous tile feature spaces rather than tied to a single foundation model.

## Key results of the paper

- On CATCH tile classification, H-optimus-1 improves from 86.2 F1 to 87.6 F1 with full TICON context.
- On HEST-Bench, H-optimus-1 improves from 0.422 PCC to 0.427 PCC with contextualized embeddings.
- On Patho-Bench slide-level tasks, TICON plus Tangle improves over Tangle on all three reported tile encoders.

## Run it

```bash
pip install sciworld
sw research 2512.21331 --mode innovate --agent claude-code
sw evaluate 2512.21331
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

