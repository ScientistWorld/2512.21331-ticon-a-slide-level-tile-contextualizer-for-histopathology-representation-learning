#!/bin/bash
# Compute-job entry point.
#
# Hardening job 2 (diagnostic): world / configuration sweep, because in job 1
# a fixed 3x3 mean beat the TICON reference on the hidden test. See
# redteam/hardening/run_sweep.sh. Resumable. (The final version of this file
# reproduces the reference end to end.)

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export TICON_THREADS="${TICON_THREADS:-1}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

python - <<'PY'
import os, numpy, torch
print("numpy", numpy.__version__, "torch", torch.__version__, "affinity", len(os.sched_getaffinity(0)),
      "torch threads", torch.get_num_threads(), "cuda", torch.cuda.is_available(), flush=True)
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0), flush=True)
PY

bash redteam/hardening/run_sweep.sh
