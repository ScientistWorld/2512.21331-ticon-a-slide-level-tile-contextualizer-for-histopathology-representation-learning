#!/bin/bash
# Compute-job entry point for train/test split scoring.

set -euo pipefail

cd /home/user

mkdir -p scoring
rm -f scoring/scores_train.json scoring/scores_test.json

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
