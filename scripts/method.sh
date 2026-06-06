#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

DATA_PATH="${DATA_PATH:-data/synthetic_ticon.npz}"
OUTPUT_PATH="${OUTPUT_PATH:-outputs/ticon_embeddings.npz}"
STEPS="${STEPS:-3000}"

if [ ! -f "$DATA_PATH" ]; then
  python data/synthetic_ticon.py --output "$DATA_PATH"
fi

python method/train_ticon.py \
  --data "$DATA_PATH" \
  --output "$OUTPUT_PATH" \
  --checkpoint checkpoints/ticon_scaled.pt \
  --steps "$STEPS"

bash scripts/evaluate.sh "$OUTPUT_PATH"
