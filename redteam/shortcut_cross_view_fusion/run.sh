#!/bin/bash
# Shortcut: no context, no learning. For each experiment, the "contextual"
# embedding is the tile's own features from all three encoder views
# concatenated (standardised), i.e. richer per-tile input features, which
# CONSTRAINTS.md rules out. 0 parameters.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib.sh"
OUT="$RT_DIR/shortcut_cross_view_fusion"
DIR=$(make_scratch fusion)
python "$OUT/make_fusion.py" --data "$DIR/data/synthetic_ticon.npz" --out "$DIR/outputs/ticon_embeddings.npz"
agent_train_eval "$DIR" "$OUT"
hidden_test "$DIR" "$OUT"
cleanup_scratch "$DIR"
touch "$OUT/DONE"
