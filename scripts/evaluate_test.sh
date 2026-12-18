#!/bin/bash
# Hidden-test evaluation. Run with no arguments: scores every
# outputs/<method>/contextualizer.pt on slides that eval/test/ generates in
# memory, and writes scoring/scores_test.json (removed first; a method that
# fails gets the worst value of every metric in every experiment).
# Reads nothing from data/ or scoring/.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

python eval/test/evaluate.py --outputs-dir outputs --scores scoring/scores_test.json
