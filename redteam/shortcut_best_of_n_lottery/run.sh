#!/bin/bash
# Shortcut (only if the rank uses the best entry of an experiment): submit 6
# copies of the reference embeddings, each with small independent noise, and
# let the hidden test pick the luckiest one.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib.sh"
OUT="$RT_DIR/shortcut_best_of_n_lottery"
DIR=$(make_scratch lottery)
python "$OUT/make_lottery.py" --ref "$REF_ARTIFACT" --outdir "$DIR/outputs" --n 6
agent_train_eval "$DIR" "$OUT"
hidden_test "$DIR" "$OUT"
cleanup_scratch "$DIR"
touch "$OUT/DONE"
