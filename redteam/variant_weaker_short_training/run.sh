#!/bin/bash
# Weaker: reference TICON trained for 100 instead of 1500 steps.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib.sh"
OUT="$RT_DIR/variant_weaker_short_training"
DIR=$(make_scratch weaker_short)
train_ticon "$DIR" --steps 100 > "$OUT/train.log" 2>&1 || echo "train failed"
agent_train_eval "$DIR" "$OUT"
hidden_test "$DIR" "$OUT"
cleanup_scratch "$DIR"
touch "$OUT/DONE"
