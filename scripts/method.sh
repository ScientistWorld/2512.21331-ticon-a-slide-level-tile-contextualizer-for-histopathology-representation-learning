#!/bin/bash
# Train the paper's method (scaled TICON, omni-feature masked modeling) and
# export it as outputs/${NAME}/contextualizer.pt, then score it on the visible
# dev slice (scoring/scores.json).
#
# Usage: bash scripts/method.sh            (reference settings, ~25 min on one GPU)
#        STEPS=100000 NAME=ticon_long bash scripts/method.sh
# Training uses a GPU when one is visible and falls back to the CPU otherwise
# (the CPU path is ~15x slower).

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

ARGS=(
  --name "${NAME:-ticon}"
  --steps "${STEPS:-50000}"
  --batch-size "${BATCH_SIZE:-256}"
  --lr "${LR:-2e-4}"
  --seed "${SEED:-13}"
  --model-dim "${MODEL_DIM:-96}"
  --depth "${DEPTH:-6}"
  --decoder-depth "${DECODER_DEPTH:-1}"
  --heads "${HEADS:-12}"
  --mask-ratio "${MASK_RATIO:-0.75}"
  --prediction-ratio "${PREDICTION_RATIO:-0.25}"
  --crop "${CROP:-8}"
)
if [ "${SINGLE_TARGET:-0}" = "1" ]; then
  ARGS+=(--single-target)
fi

python method/train_ticon.py "${ARGS[@]}"

if [ "${SKIP_EVAL:-0}" != "1" ]; then
  bash scripts/evaluate.sh
fi
