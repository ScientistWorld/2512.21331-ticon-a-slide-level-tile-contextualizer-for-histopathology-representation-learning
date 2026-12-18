#!/bin/bash
# Reproduce the gym's reference end to end (about 1 h with one GPU for training;
# scoring runs on the CPU):
# verify data, train TICON (reference) and the single-target ablation, score
# them with the built-in baselines on the visible and hidden slices.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

mkdir -p outputs checkpoints scoring
bash scripts/download.sh

SKIP_EVAL=1 bash scripts/method.sh
SKIP_EVAL=1 bash scripts/baseline.sh

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
bash scripts/evaluate.sh
python validate.py
