#!/bin/bash
# Visible train-slice evaluation for exported embedding artifacts.
#
# Contract mirrors scripts/evaluate.sh:
#   bash scripts/evaluate_train.sh [embedding_artifact.npz] [encoder_id]
#
# With no artifact argument, this enumerates all outputs/*.npz artifacts so a
# future agent's added variants are included without hardcoded method names.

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

ARGS=(
  --data "$DATA_PATH"
  --encoder-id "$ENCODER_ID"
  --scores scoring/scores_train.json
  --outputs-dir "$OUTPUTS_DIR"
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

python eval/train/evaluate_embeddings.py "${ARGS[@]}"
