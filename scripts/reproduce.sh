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

python method/train_ticon.py \
  --data data/synthetic_ticon.npz \
  --output outputs/ticon_single_target_embeddings.npz \
  --checkpoint checkpoints/ticon_single_target_scaled.pt \
  --steps "${SINGLE_TARGET_STEPS:-1500}" \
  --single-target

CONTEXTUAL_NAME=ticon_ind_contextual \
ISOLATED_NAME=__skip__ \
MERGE_FLAG=1 \
BASELINE_FLAG=0 \
  bash scripts/evaluate.sh outputs/ticon_single_target_embeddings.npz

python validate.py --compare
