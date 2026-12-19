#!/bin/bash
# Compute-job entry point: reproduce the gym's reference end to end.
#
# Builds the public benchmark artifact if it is missing (normally it is
# committed), then runs scripts/reproduce.sh: verify data, train TICON (the
# reference) and the single-target ablation, and score them with the built-in
# baselines on the visible dev slice and the hidden test.
# Training uses a GPU when one is visible (~13 min per model); on a single CPU
# it is ~30x slower. The hardening check that produced HARDENING.md is
# redteam/hardening/run_checks.sh + run_better.sh (not run here).

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export TICON_THREADS="${TICON_THREADS:-1}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

if [ ! -f data/ticon_benchmark.npz ]; then
  python eval/test/world.py --build-public data/ticon_benchmark.npz
fi
bash scripts/reproduce.sh
