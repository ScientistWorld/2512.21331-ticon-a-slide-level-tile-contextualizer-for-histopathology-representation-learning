#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

DATA_PATH="${1:-data/synthetic_ticon.npz}"
OUTPUT_PATH="${2:-outputs/baseline_embeddings.npz}"

if [ ! -f "$DATA_PATH" ]; then
  python data/synthetic_ticon.py --output "$DATA_PATH"
fi

python baseline/export_baseline.py --data "$DATA_PATH" --output "$OUTPUT_PATH"
bash scripts/evaluate.sh "$OUTPUT_PATH"
