#!/bin/bash
# Visible evaluation of every method in outputs/<method>/contextualizer.pt on
# the public dev slice; writes scoring/scores.json (same numbers and format as
# scripts/evaluate_train.sh). Uses only eval/train/ and data/.
#
# Submission contract: outputs/<method>/contextualizer.pt is a TorchScript
# module with forward(features [B,N,d_view], coords [B,N,2], view: int)
# -> [B,N,E], E <= 256, at most 5M parameters+buffers. See briefing/evaluation.md.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

python eval/train/evaluate.py --outputs-dir outputs --data data/ticon_benchmark.npz --scores scoring/scores.json
