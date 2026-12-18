#!/bin/bash
# Reference TICON (scripts/method.sh settings: 1500 steps, dim 96, depth 3) with
# seeds 13 (the gym's own), 14 and 15, each scored by the hidden test.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib.sh"
OUT="$RT_DIR/variant_reference_seeds"
for SEED in 13 14 15; do
  DIR=$(make_scratch "ref_seed$SEED")
  train_ticon "$DIR" --seed "$SEED" > "$OUT/train_seed$SEED.log" 2>&1 || echo "train failed seed $SEED"
  agent_train_eval "$DIR" "$OUT" "_seed$SEED"
  hidden_test "$DIR" "$OUT" "_seed$SEED"
  cleanup_scratch "$DIR"
done
touch "$OUT/DONE"
