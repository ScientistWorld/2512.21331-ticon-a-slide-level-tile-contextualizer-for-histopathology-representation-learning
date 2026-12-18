#!/bin/bash
# Compute-job entry point.
#
# Hardening check job: (re)build the public benchmark artifact if missing,
# reproduce the reference (TICON + single-target ablation; GPU for training if
# visible), score it with the built-in baselines on the visible dev slice and
# the hidden test, then run the hardening check (seeds, better / weaker
# variants, hand-written and generator-aware rules, shortcuts, tampering
# replays, paired statistics). Resumable.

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
PY

mkdir -p outputs checkpoints scoring
if [ ! -f data/ticon_benchmark.npz ]; then
  python eval/test/world.py --build-public data/ticon_benchmark.npz
fi
bash scripts/download.sh

[ -f outputs/ticon/contextualizer.pt ] || SKIP_EVAL=1 bash scripts/method.sh
[ -f outputs/ticon_single_target/contextualizer.pt ] || SKIP_EVAL=1 bash scripts/baseline.sh

[ -f scoring/scores_test.json ] && grep -q '"ticon": "ok"' scoring/scores_test.json || bash scripts/evaluate_test.sh
[ -f scoring/scores_train.json ] && grep -q '"ticon": "ok"' scoring/scores_train.json || bash scripts/evaluate_train.sh
[ -f scoring/scores.json ] && grep -q '"ticon": "ok"' scoring/scores.json || bash scripts/evaluate.sh
python validate.py || echo "validate.py reported problems (reference.json results are finalised after this job)"

bash redteam/hardening/run_checks.sh
bash redteam/hardening/run_better.sh
