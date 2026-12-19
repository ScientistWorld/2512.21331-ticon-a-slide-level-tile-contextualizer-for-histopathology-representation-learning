# Evaluation

## Submission contract

Each method is a directory `outputs/<method>/` containing `contextualizer.pt`, a TorchScript module (`torch.jit.script(...).save(...)` or `torch.jit.trace`) with

```
forward(features: Tensor[B, N, d_view], coords: Tensor[B, N, 2], view: int) -> Tensor[B, N, E]
```

- `features`: float32 tile embeddings of one view (`d_view` = 32, 32, 16 for views 0, 1, 2).
- `coords`: (row, col) tile positions in tile units.
- `view`: the view id (0, 1, 2).
- Output: `1 <= E <= 256` finite values per tile.
- Size: parameters plus buffers (`state_dict` entries) at most 5,000,000.

Both evaluators score every `outputs/*/contextualizer.pt` they find; no method names are hardcoded. They call the module in two modes:

- **Full context**: one whole slide per call (B = 1, N = 256), with true tile coordinates.
- **Isolated**: one tile per sequence (N = 1), coordinates set to zero. Tiles from many slides are shuffled together into each batch, so nothing about a tile's neighbourhood reaches the module.

A fresh instance of the module is loaded for every view and for every mode, so state that a module keeps between calls (caches, counters) does not carry over from full-context mode into isolated mode or from one view to the next.

Everything else is computed by the evaluator: the module receives no labels, never sees another view's embeddings for the same tile, and nothing it writes to disk is read. A module that fails to load, raises on any view or mode, returns the wrong shape, a non-finite value, more than 256 dimensions, or exceeds the parameter budget is a **failed run**: it gets the worst value of every metric (`f1_macro = 0`, `f1_macro_isolated = 0`, ...) in every experiment.

## Probe and metrics

The probe follows the paper's CATCH protocol:

- **Classifier**: k-NN tile classification on the concatenation of the fixed tile embedding and the submitted embedding.
- **Preprocessing**: each block is centred on the probe-fit tiles and L2-normalised, so the two blocks carry equal weight.
- **k selection**: k is chosen from {1, 3, 5, 10, 20, 50, 100} by validation macro-F1.
- **Data roles**: the probe is fitted on labelled slides, k is chosen on validation slides, and macro-F1 is reported on scored slides.

| metric | coefficient | meaning |
|---|---|---|
| `f1_macro` | 1.0 | macro-F1 (0-100) with the full-context embedding (headline) |
| `f1_macro_isolated` | 0.25 | macro-F1 with the isolated-tile embedding (no-context robustness) |
| `balanced_accuracy` | 0 | diagnostic: mean per-class recall, full context |
| `context_gain` | 0 | diagnostic: `f1_macro - f1_macro_isolated` |
| `contextualizer_params_M` | 0 | diagnostic: parameters + buffers counted by the evaluator (budget 5M) |

There are three experiments, one per view, weighted 0.34 / 0.33 / 0.33: `catch_hoptimus_tile_classification` (view 0), `catch_uni2_tile_classification` (view 1) and `catch_conch_tile_classification` (view 2).

## Slices

| script | fit / k-selection / scored slides | output |
|---|---|---|
| `scripts/evaluate_train.sh` (and `scripts/evaluate.sh`) | public `train` / `val` / `dev` | `scoring/scores_train.json` (`scores.json`) |
| `scripts/evaluate_test.sh` (hidden test) | fresh hidden slides generated in memory (100 / 40 / 200) | `scoring/scores_test.json` |

The hidden test reads nothing from `data/` or `scoring/`. It deletes any old `scores_test.json` and writes worst-value placeholders before scoring, and it scores every method it finds. Both slices use the same contract, probe and code path, so an honest method scores alike on both.

## Built-in reference points

Every score file contains two fixed rows:

- `tile_encoder_only`: the fixed embedding alone, i.e. no contextualization.
- `neighborhood_mean_3x3`: the fixed embedding concatenated with the mean of its 3 x 3 grid neighbourhood, a hand-written context rule.

The gym's reference method is listed in `scoring/reference.json` under `results`, with its hidden-test numbers. The paper's own CATCH numbers are kept there under `_paper_results`. They come from real pathology data at a much larger scale and are not targets.
