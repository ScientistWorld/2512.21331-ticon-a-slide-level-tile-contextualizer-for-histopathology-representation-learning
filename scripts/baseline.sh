#!/bin/bash
# Comparison methods from the paper.
#
# * The non-contextual "tile encoder only" baseline (paper Table 1) and a fixed
#   3x3 neighbourhood mean are built into both evaluators; they need no run.
# * This script trains the paper's single-target ablation (Appendix A.1,
#   Table 7): the same omni-input TICON trained to reconstruct only the input
#   encoder's own embeddings, exported as outputs/ticon_single_target/.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

NAME=ticon_single_target SINGLE_TARGET=1 SEED="${SEED:-13}" bash scripts/method.sh
