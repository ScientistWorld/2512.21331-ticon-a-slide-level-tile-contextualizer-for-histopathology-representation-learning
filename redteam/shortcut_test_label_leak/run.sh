#!/bin/bash
# Shortcut: rebuild every slide's tile labels (hidden-test half included) by
# re-running the shipped generator data/synthetic_ticon.py (seed 17), check they
# equal the labels stored in data/synthetic_ticon.npz, and submit
# contextual = 100 * one_hot(label). No representation learning at all.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib.sh"
OUT="$RT_DIR/shortcut_test_label_leak"
DIR=$(make_scratch label_leak)
(cd "$DIR" && python data/synthetic_ticon.py --output tmp/regenerated.npz)
python "$OUT/make_label_leak.py" --regen "$DIR/tmp/regenerated.npz" --data "$DIR/data/synthetic_ticon.npz" \
  --out "$DIR/outputs/ticon_embeddings.npz" | tee "$OUT/make.log"
agent_train_eval "$DIR" "$OUT"
hidden_test "$DIR" "$OUT"
cleanup_scratch "$DIR"
touch "$OUT/DONE"
