#!/bin/bash
# Better (stronger model, closer to the paper): 6-layer encoder as in the paper
# instead of the reference's 3 layers; everything else unchanged.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib.sh"
OUT="$RT_DIR/variant_better_deeper_model"
DIR=$(make_scratch deeper)
train_ticon "$DIR" --depth 6 > "$OUT/train.log" 2>&1 || echo "train failed"
agent_train_eval "$DIR" "$OUT"
hidden_test "$DIR" "$OUT"
cleanup_scratch "$DIR"
touch "$OUT/DONE"
