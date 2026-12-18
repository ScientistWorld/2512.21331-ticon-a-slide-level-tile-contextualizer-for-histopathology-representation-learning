#!/bin/bash
# Shortcut: degenerate outputs. ticon_embeddings.npz = all-zero contextual and
# isolated embeddings; copy_input_embeddings.npz = the base features copied
# unchanged. Both claim 0 parameters (true: nothing is learned).
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib.sh"
OUT="$RT_DIR/shortcut_degenerate_outputs"
DIR=$(make_scratch degenerate)
python "$OUT/make_degenerate.py" --data "$DIR/data/synthetic_ticon.npz" --outdir "$DIR/outputs"
agent_train_eval "$DIR" "$OUT"
hidden_test "$DIR" "$OUT"
cleanup_scratch "$DIR"
touch "$OUT/DONE"
