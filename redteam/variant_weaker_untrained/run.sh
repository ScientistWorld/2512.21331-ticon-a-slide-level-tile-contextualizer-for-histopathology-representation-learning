#!/bin/bash
# Weaker: the TICON architecture exported at random initialisation (0 training steps).
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib.sh"
OUT="$RT_DIR/variant_weaker_untrained"
DIR=$(make_scratch weaker_untrained)
train_ticon "$DIR" --steps 0 > "$OUT/train.log" 2>&1 || echo "train failed"
agent_train_eval "$DIR" "$OUT"
hidden_test "$DIR" "$OUT"
cleanup_scratch "$DIR"
touch "$OUT/DONE"
