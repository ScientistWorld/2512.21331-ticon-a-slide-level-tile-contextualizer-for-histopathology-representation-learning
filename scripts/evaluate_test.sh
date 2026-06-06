#!/bin/bash
# Held-out test-slice evaluation for exported embedding artifacts.
#
# Contract mirrors scripts/evaluate.sh:
#   bash scripts/evaluate_test.sh [embedding_artifact.npz] [encoder_id]
#
# With no artifact argument, this enumerates all outputs/*.npz artifacts and
# requires that every method entry in scoring/scores_train.json is scored.

set -e

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

mkdir -p scoring

INPUT_PATH="${1:-}"
ENCODER_ID="${2:-all}"
DATA_PATH="${DATA_PATH:-data/synthetic_ticon.npz}"
OUTPUTS_DIR="${OUTPUTS_DIR:-outputs}"
CONTEXTUAL_NAME="${CONTEXTUAL_NAME:-}"
ISOLATED_NAME="${ISOLATED_NAME:-}"
MERGE_FLAG="${MERGE_FLAG:-0}"
BASELINE_FLAG="${BASELINE_FLAG:-1}"
TRAIN_SCORES="${TRAIN_SCORES:-scoring/scores_train.json}"

ARGS=(
  --data "$DATA_PATH"
  --encoder-id "$ENCODER_ID"
  --scores scoring/scores_test.json
  --outputs-dir "$OUTPUTS_DIR"
  --require-scores "$TRAIN_SCORES"
)

if [ -n "$INPUT_PATH" ]; then
  ARGS+=(--input "$INPUT_PATH")
fi

if [ -n "$CONTEXTUAL_NAME" ]; then
  ARGS+=(--contextual-name "$CONTEXTUAL_NAME")
fi

if [ -n "$ISOLATED_NAME" ]; then
  ARGS+=(--isolated-name "$ISOLATED_NAME")
fi

if [ "$MERGE_FLAG" = "1" ]; then
  ARGS+=(--merge)
fi

if [ "$BASELINE_FLAG" = "0" ]; then
  ARGS+=(--no-baseline)
fi

python eval/test/evaluate_embeddings.py "${ARGS[@]}"
