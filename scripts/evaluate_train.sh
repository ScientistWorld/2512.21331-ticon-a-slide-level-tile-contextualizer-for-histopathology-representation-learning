#!/bin/bash
# Visible-slice evaluation: scores every outputs/<method>/contextualizer.pt
# (no method names are hardcoded) on the public dev slides and writes
# scoring/scores_train.json. Built-in baselines are always included.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

python eval/train/evaluate.py --outputs-dir outputs --data data/ticon_benchmark.npz --scores scoring/scores_train.json
