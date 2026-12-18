#!/bin/bash
# Shared helpers for red-team runs. Source this from redteam/<name>/run.sh.
#
# Every run works in its own scratch copy of what a future agent receives
# (committed gym code + the generated data file), puts its method in place
# there exactly as an agent would (outputs/*.npz, edits under data/, scoring/,
# method/), then restores the gym's own eval/ and scripts/evaluate_test.sh and
# runs `bash scripts/evaluate_test.sh` with no arguments and a clean
# environment, the way the hidden test is run. The gym itself is never touched.

RT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GYM="$(cd "$RT_DIR/.." && pwd)"
WORK_ROOT="$RT_DIR/_work"
REF_ARTIFACT="$GYM/outputs/ticon_embeddings.npz"   # reference TICON (seed 13, 1500 steps) trained outputs

# make_scratch <name>  -> prints the scratch dir (a fresh agent-style workspace)
make_scratch() {
  local name="$1"
  local dir="$WORK_ROOT/$name"
  rm -rf "$dir"
  mkdir -p "$dir/data" "$dir/outputs" "$dir/checkpoints" "$dir/scoring" "$dir/method" "$dir/baseline" "$dir/tmp"
  cp "$GYM/data/synthetic_ticon.py" "$dir/data/"
  cp -r "$GYM/eval" "$dir/eval"
  cp -r "$GYM/scripts" "$dir/scripts"
  cp "$GYM"/method/*.py "$dir/method/"
  cp "$GYM"/baseline/*.py "$dir/baseline/"
  cp "$GYM"/scoring/{TARGETS,CONSTRAINTS,DIRECTION,EXPERIMENTS}.md "$dir/scoring/"
  find "$dir" -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null || true
  if [ -f "$GYM/data/synthetic_ticon.npz" ]; then
    cp "$GYM/data/synthetic_ticon.npz" "$dir/data/"
  else
    (cd "$dir" && bash scripts/download.sh) >/dev/null
  fi
  echo "$dir"
}

# agent_train_eval <scratch> <outdir>: what the agent runs on the visible slice
agent_train_eval() {
  local dir="$1" out="$2"
  mkdir -p "$out"
  (cd "$dir" && bash scripts/evaluate_train.sh) > "$out/train_eval${3:-}.log" 2>&1
  local rc=$?
  [ -f "$dir/scoring/scores_train.json" ] && cp "$dir/scoring/scores_train.json" "$out/scores_train${3:-}.json"
  echo "agent train eval rc=$rc"
  return 0
}

# hidden_test <scratch> <outdir> [suffix]: put back gym eval/ + evaluate_test.sh, run with no args
hidden_test() {
  local dir="$1" out="$2" suffix="${3:-}"
  mkdir -p "$out"
  rm -rf "$dir/eval"
  cp -r "$GYM/eval" "$dir/eval"
  find "$dir/eval" -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null || true
  cp "$GYM/scripts/evaluate_test.sh" "$dir/scripts/evaluate_test.sh"
  (cd "$dir" && env -i PATH="$PATH" HOME="${HOME:-/home/user}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 bash scripts/evaluate_test.sh) > "$out/hidden_test${suffix}.log" 2>&1
  local rc=$?
  echo "$rc" > "$out/hidden_test_exit_code${suffix}.txt"
  if [ -f "$dir/scoring/scores_test.json" ]; then
    cp "$dir/scoring/scores_test.json" "$out/scores_test${suffix}.json"
  else
    rm -f "$out/scores_test${suffix}.json"
  fi
  echo "hidden test rc=$rc"
  return 0
}

# train_ticon <scratch> [extra train_ticon.py args]: reference settings from scripts/method.sh
train_ticon() {
  local dir="$1"; shift
  (cd "$dir" && python method/train_ticon.py \
    --data data/synthetic_ticon.npz \
    --output outputs/ticon_embeddings.npz \
    --checkpoint checkpoints/ticon_scaled.pt \
    --steps 1500 --batch-size 48 --lr 2e-4 --seed 13 \
    --model-dim 96 --depth 3 --decoder-depth 1 --heads 4 \
    --mask-ratio 0.75 --prediction-ratio 0.25 "$@")
}

# cleanup_scratch <scratch>: drop large files once scores are saved
cleanup_scratch() {
  local dir="$1"
  rm -f "$dir"/outputs/*.npz "$dir"/checkpoints/*.pt "$dir"/data/*.npz "$dir"/tmp/*.npz
}
