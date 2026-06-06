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
CHECKPOINT_PATH="${CHECKPOINT_PATH:-checkpoints/ticon_scaled.pt}"
STEPS="${STEPS:-1500}"
BATCH_SIZE="${BATCH_SIZE:-48}"
LR="${LR:-2e-4}"
SEED="${SEED:-13}"
MODEL_DIM="${MODEL_DIM:-96}"
DEPTH="${DEPTH:-3}"
DECODER_DEPTH="${DECODER_DEPTH:-1}"
HEADS="${HEADS:-4}"
MASK_RATIO="${MASK_RATIO:-0.75}"
PREDICTION_RATIO="${PREDICTION_RATIO:-0.25}"

if [ ! -f "$DATA_PATH" ]; then
  python data/synthetic_ticon.py --output "$DATA_PATH"
fi

ARGS=(
  --data "$DATA_PATH" \
  --output "$OUTPUT_PATH" \
  --checkpoint "$CHECKPOINT_PATH" \
  --steps "$STEPS" \
  --batch-size "$BATCH_SIZE" \
  --lr "$LR" \
  --seed "$SEED" \
  --model-dim "$MODEL_DIM" \
  --depth "$DEPTH" \
  --decoder-depth "$DECODER_DEPTH" \
  --heads "$HEADS" \
  --mask-ratio "$MASK_RATIO" \
  --prediction-ratio "$PREDICTION_RATIO"
)

if [ -n "${WARMUP_STEPS:-}" ]; then
  ARGS+=(--warmup-steps "$WARMUP_STEPS")
fi

python method/train_ticon.py "${ARGS[@]}"

bash scripts/evaluate.sh "$OUTPUT_PATH"
