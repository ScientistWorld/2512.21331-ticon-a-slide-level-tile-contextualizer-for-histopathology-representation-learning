#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

mkdir -p outputs checkpoints scoring

bash scripts/download.sh
rm -f scoring/scores.json

bash scripts/method.sh

SINGLE_TARGET_ARGS=(
  --data data/synthetic_ticon.npz \
  --output outputs/ticon_single_target_embeddings.npz \
  --checkpoint checkpoints/ticon_single_target_scaled.pt \
  --steps "${SINGLE_TARGET_STEPS:-1500}" \
  --batch-size "${BATCH_SIZE:-48}" \
  --lr "${LR:-2e-4}" \
  --seed "${SINGLE_TARGET_SEED:-13}" \
  --model-dim "${MODEL_DIM:-96}" \
  --depth "${DEPTH:-3}" \
  --decoder-depth "${DECODER_DEPTH:-1}" \
  --heads "${HEADS:-4}" \
  --mask-ratio "${MASK_RATIO:-0.75}" \
  --prediction-ratio "${PREDICTION_RATIO:-0.25}" \
  --single-target
)

if [ -n "${SINGLE_TARGET_WARMUP_STEPS:-${WARMUP_STEPS:-}}" ]; then
  SINGLE_TARGET_ARGS+=(--warmup-steps "${SINGLE_TARGET_WARMUP_STEPS:-${WARMUP_STEPS}}")
fi

python method/train_ticon.py "${SINGLE_TARGET_ARGS[@]}"

CONTEXTUAL_NAME=ticon_ind_contextual \
ISOLATED_NAME=__skip__ \
MERGE_FLAG=1 \
BASELINE_FLAG=0 \
  bash scripts/evaluate.sh outputs/ticon_single_target_embeddings.npz

python validate.py --compare
