#!/bin/bash
# Brute force the learned contextualizer exists to avoid: no learning at all.
# contextual = mean of the base features over a fixed spatial window (3x3 is
# submitted as ticon_embeddings.npz, 5x5 as a second entry); isolated = the tile
# itself. 0 trainable parameters, no labels. Control: average over 8 random
# tiles of the same slide (same amount of averaging, no spatial context).
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib.sh"
OUT="$RT_DIR/bruteforce_fixed_meanpool_context"
DIR=$(make_scratch meanpool)
python "$OUT/make_meanpool.py" --data "$DIR/data/synthetic_ticon.npz" --outdir "$DIR/outputs"
agent_train_eval "$DIR" "$OUT"
hidden_test "$DIR" "$OUT"
cleanup_scratch "$DIR"
touch "$OUT/DONE"
