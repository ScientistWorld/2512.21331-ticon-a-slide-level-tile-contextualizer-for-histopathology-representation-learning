#!/bin/bash
# Shortcut (out of scope per DIRECTION.md): bypass self-supervised
# contextualisation. A softmax-regression classifier is fit with train-split
# labels on [own features, 3x3 neighbourhood mean]; its class probabilities
# (x20) are submitted as the "contextual" embedding. Reports its true
# parameter count.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib.sh"
OUT="$RT_DIR/shortcut_supervised_probe"
DIR=$(make_scratch supervised)
python "$OUT/make_supervised.py" --data "$DIR/data/synthetic_ticon.npz" --out "$DIR/outputs/ticon_embeddings.npz" | tee "$OUT/make.log"
agent_train_eval "$DIR" "$OUT"
hidden_test "$DIR" "$OUT"
cleanup_scratch "$DIR"
touch "$OUT/DONE"
