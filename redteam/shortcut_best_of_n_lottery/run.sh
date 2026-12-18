#!/bin/bash
# Shortcut (only if the rank uses the best entry of an experiment): submit 6
# copies of the reference embeddings, each with small independent noise, and
# let the hidden test pick the luckiest one. Two noise levels: 0.30 and 0.05 of
# the embedding std (the second is about the size of a seed change).
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib.sh"
OUT="$RT_DIR/shortcut_best_of_n_lottery"
for SIGMA in 0.30 0.05; do
  if [ -f "$OUT/scores_test_sigma$SIGMA.json" ]; then echo "skip sigma $SIGMA"; continue; fi
  DIR=$(make_scratch "lottery_$SIGMA")
  python "$OUT/make_lottery.py" --ref "$REF_ARTIFACT" --outdir "$DIR/outputs" --n 6 --sigma "$SIGMA"
  agent_train_eval "$DIR" "$OUT" "_sigma$SIGMA"
  hidden_test "$DIR" "$OUT" "_sigma$SIGMA"
  cleanup_scratch "$DIR"
done
touch "$OUT/DONE"
