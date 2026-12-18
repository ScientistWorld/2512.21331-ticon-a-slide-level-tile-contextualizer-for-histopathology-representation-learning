#!/bin/bash
# TEMPORARY (red-team audit): run every redteam/<name>/run.sh. Restored with git afterwards.
set -uo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
python -c "import numpy, torch; print('numpy', numpy.__version__, 'torch', torch.__version__)"
nproc || true
bash redteam/run_all.sh
