#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script must be SELF-CONTAINED using only code in eval/.
# Do NOT import from method/ — evaluate.sh must work even when the
# paper's method code is hidden from a scientist agent.
#
# Design it so that anyone following the same output format can run
# this script to evaluate their results.
#
# OUTPUT CONTRACT: This script MUST write scoring/scores.json containing
# a JSON dict nested by experiment, e.g.:
#   {"imagenet_classification": {"top1_accuracy": 82.1, "top5_accuracy": 94.8}}
# Experiment and metric names must match the keys in scoring/reference.json.
# This file is read by the system for automated comparison.
#
# Example usage:
#   ./evaluate.sh <method_and_run_name>                             # evaluate with defaults
#   ./evaluate.sh <method_and_run_name> checkpoints/epoch_10.pt     # evaluate a specific checkpoint
#
# Called from run.sh after training, or independently.

set -e

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

mkdir -p scoring

INPUT_PATH="${1:-outputs/ticon_embeddings.npz}"
ENCODER_ID="${2:-all}"
DATA_PATH="${DATA_PATH:-data/synthetic_ticon.npz}"
CONTEXTUAL_NAME="${CONTEXTUAL_NAME:-ticon_contextual}"
ISOLATED_NAME="${ISOLATED_NAME:-ticon_isolated}"
MERGE_FLAG="${MERGE_FLAG:-0}"
BASELINE_FLAG="${BASELINE_FLAG:-1}"

ARGS=(
  --input "$INPUT_PATH"
  --data "$DATA_PATH"
  --encoder-id "$ENCODER_ID"
  --scores scoring/scores.json
  --contextual-name "$CONTEXTUAL_NAME"
  --isolated-name "$ISOLATED_NAME"
)

if [ "$MERGE_FLAG" = "1" ]; then
  ARGS+=(--merge)
fi

if [ "$BASELINE_FLAG" = "0" ]; then
  ARGS+=(--no-baseline)
fi

python eval/evaluate_embeddings.py "${ARGS[@]}"
