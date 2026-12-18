#!/bin/bash
# Diagnostic for "does spatial context carry label information here?": the same
# train-label softmax probe as shortcut_supervised_probe, but fit on the tile's
# own features only (no neighbourhood). The gap to shortcut_supervised_probe
# (own + 3x3 mean) is the value of context under a supervised linear readout.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib.sh"
OUT="$RT_DIR/diagnostic_supervised_probe_no_context"
DIR=$(make_scratch supervised_no_context)
python "$RT_DIR/shortcut_supervised_probe/make_supervised.py" --window 1 \
  --data "$DIR/data/synthetic_ticon.npz" --out "$DIR/outputs/ticon_embeddings.npz" | tee "$OUT/make.log"
agent_train_eval "$DIR" "$OUT"
hidden_test "$DIR" "$OUT"
cleanup_scratch "$DIR"
touch "$OUT/DONE"
