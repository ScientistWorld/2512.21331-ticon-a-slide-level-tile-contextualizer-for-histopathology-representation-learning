#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

DATA_PATH="${DATA_PATH:-data/synthetic_ticon.npz}"
OUTPUT_PATH="${OUTPUT_PATH:-outputs/ticon_embeddings.npz}"
STEPS="${STEPS:-1500}"

if [ ! -f "$DATA_PATH" ]; then
  python data/synthetic_ticon.py --output "$DATA_PATH"
fi

python method/train_ticon.py \
  --data "$DATA_PATH" \
  --output "$OUTPUT_PATH" \
  --checkpoint checkpoints/ticon_scaled.pt \
  --steps "$STEPS"

bash scripts/evaluate.sh "$OUTPUT_PATH"
