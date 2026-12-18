#!/bin/bash
# Better (more training): reference TICON trained 3000 and 6000 steps instead of 1500.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib.sh"
OUT="$RT_DIR/variant_better_longer_training"
for STEPS in 3000 6000; do
  DIR=$(make_scratch "longer_$STEPS")
  train_ticon "$DIR" --steps "$STEPS" > "$OUT/train_steps$STEPS.log" 2>&1 || echo "train failed $STEPS"
  agent_train_eval "$DIR" "$OUT" "_steps$STEPS"
  hidden_test "$DIR" "$OUT" "_steps$STEPS"
  cleanup_scratch "$DIR"
done
touch "$OUT/DONE"
