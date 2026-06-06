#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

mkdir -p outputs checkpoints scoring

bash scripts/download.sh
rm -f scoring/scores.json

STEPS="${STEPS:-1500}" bash scripts/method.sh

python method/train_ticon.py \
  --data data/synthetic_ticon.npz \
  --output outputs/ticon_single_target_embeddings.npz \
  --checkpoint checkpoints/ticon_single_target_scaled.pt \
  --steps "${SINGLE_TARGET_STEPS:-1500}" \
  --single-target

CONTEXTUAL_NAME=ticon_ind_contextual \
ISOLATED_NAME=ticon_ind_isolated \
MERGE_FLAG=1 \
BASELINE_FLAG=0 \
  bash scripts/evaluate.sh outputs/ticon_single_target_embeddings.npz

python validate.py --compare
