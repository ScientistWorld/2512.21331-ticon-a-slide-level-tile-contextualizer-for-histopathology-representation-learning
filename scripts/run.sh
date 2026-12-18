#!/bin/bash
# TEMPORARY (red-team audit): run every redteam/<name>/run.sh. Restored with git afterwards.
set -uo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
# The job gets 1 CPU but the container sees more: pin BLAS/torch to one thread
# (the previous attempt ran ~8 s per training step from oversubscription).
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -c "import os, numpy, torch; print('numpy', numpy.__version__, 'torch', torch.__version__, 'affinity', len(os.sched_getaffinity(0)), 'torch threads', torch.get_num_threads())"
bash redteam/run_all.sh
