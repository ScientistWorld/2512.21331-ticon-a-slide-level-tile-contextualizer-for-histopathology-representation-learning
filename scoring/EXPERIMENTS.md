# Experiment Overview

## catch_hoptimus_tile_classification

Tests the central benchmark question on the first fixed encoder view: whether a representation system improves local tile classification on slide-like grids whose tile labels are partly ambiguous without surrounding context. This experiment compares the fixed non-contextual feature baseline, an isolated-tile representation, and a full-context representation under the same downstream classifier and test split.

## catch_uni2_tile_classification

Repeats the same tile-classification target on the second fixed encoder view. This checks whether an improvement comes from context being useful across a different feature space rather than from a peculiarity of one embedding view.

## catch_conch_tile_classification

Repeats the same tile-classification target on the third fixed encoder view. Together with the other two rows, this gives future agents a small multi-view benchmark surface while holding the dataset, splits, and scoring rule fixed.
