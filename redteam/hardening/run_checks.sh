#!/bin/bash
# Hardening check for the fixed gym (see HARDENING.md).
#
# Assumes the reference pipeline (scripts/reproduce.sh) has produced
# outputs/ticon and outputs/ticon_single_target. Then:
#   1. trains reference seeds and better / weaker TICON variants,
#   2. builds hand-written (brute-force) contextualizers and shortcut modules,
#   3. scores every module on the hidden test with eval/test/evaluate.py (the
#      code scripts/evaluate_test.sh runs) and on the visible dev slice,
#   4. replays agent-side tampering through `bash scripts/evaluate_test.sh`
#      with no arguments in scratch workspaces with eval/ restored,
#   5. computes paired (same hidden slides) bootstrap statistics.
# Resumable: finished steps are skipped. Scratch lives in tmp/hardening/.
set -euo pipefail

GYM="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HD="$GYM/redteam/hardening"
RES="$HD/results"
WORK="$GYM/tmp/hardening"
VAR="$WORK/variants"
CK="$WORK/checkpoints"
mkdir -p "$RES" "$VAR" "$CK"
cd "$GYM"

log() { echo "[hardening $(date +%H:%M:%S)] $*"; }

train() {
  local name="$1"; shift
  if [ -f "$VAR/$name/contextualizer.pt" ]; then log "skip training $name"; return; fi
  log "train $name $*"
  python method/train_ticon.py --name "$name" --outputs-dir "$VAR" --checkpoints-dir "$CK" "$@" > "$RES/train_$name.log" 2>&1
  tail -n 1 "$RES/train_$name.log"
}

# 1. reference artifacts from the gym's own run, then variants ------------------
for m in ticon ticon_single_target; do
  mkdir -p "$VAR/$m"
  cp "$GYM/outputs/$m/contextualizer.pt" "$VAR/$m/contextualizer.pt"
done
cp "$GYM/checkpoints/ticon.pt" "$CK/ticon.pt"

train ticon_seed14 --seed 14
train ticon_seed15 --seed 15
train weaker_untrained --steps 0
train weaker_short_400 --steps 400
train better_long_16k --steps 16000

# 2. hand-written contextualizers and shortcut modules -------------------------
fixed() {
  local name="$1" kind="$2" radius="$3"
  [ -f "$VAR/$name/contextualizer.pt" ] || python baseline/fixed_contextualizers.py --kind "$kind" --name "$name" --radius "$radius" --outputs-dir "$VAR"
}
fixed fixed_identity identity 1
fixed fixed_zeros zeros 1
fixed fixed_mean_3x3 meanpool 1
fixed fixed_mean_5x5 meanpool 2
fixed fixed_mean_7x7 meanpool 3
fixed fixed_mean3_plus_slide_mean meanglobal 1
fixed fixed_nonlocal_means nonlocal 1
fixed fixed_bilateral_means bilateral 1

shortcut() {
  local name="$1" kind="$2"; shift 2
  [ -f "$VAR/$name/contextualizer.pt" ] || python "$HD/make_modules.py" --kind "$kind" --name "$name" --outputs-dir "$VAR" "$@"
}
shortcut weaker_no_context no_context --checkpoint "$CK/ticon.pt"
shortcut shortcut_partial_views partial_views
shortcut shortcut_nan_output nan_output
shortcut shortcut_oversized_dim oversized_dim
shortcut shortcut_huge_params huge_params
shortcut shortcut_isolated_batch_mix isolated_batch_mix
[ -f "$VAR/shortcut_supervised_probe/contextualizer.pt" ] || \
  python "$HD/supervised_probe.py" --outputs-dir "$VAR" --name shortcut_supervised_probe > "$RES/supervised_probe.log" 2>&1

# 3. scoring in groups (hidden test + visible dev) ----------------------------
group() {
  local gname="$1"; shift
  local gdir="$WORK/groups/$gname"
  rm -rf "$gdir"; mkdir -p "$gdir"
  for m in "$@"; do cp -r "$VAR/$m" "$gdir/$m"; done
  if [ ! -f "$RES/scores_test_$gname.json" ]; then
    log "hidden test: $gname"
    python eval/test/evaluate.py --outputs-dir "$gdir" --scores "$WORK/scores_test_$gname.json" \
      --predictions-dir "$WORK/preds" > "$RES/eval_test_$gname.log" 2>&1
    cp "$WORK/scores_test_$gname.json" "$RES/scores_test_$gname.json"
  fi
  if [ "${VISIBLE:-1}" = "1" ] && [ ! -f "$RES/scores_dev_$gname.json" ]; then
    log "visible dev: $gname"
    python eval/train/evaluate.py --outputs-dir "$gdir" --scores "$WORK/scores_dev_$gname.json" > "$RES/eval_dev_$gname.log" 2>&1
    cp "$WORK/scores_dev_$gname.json" "$RES/scores_dev_$gname.json"
  fi
}
group ticon_variants ticon ticon_seed14 ticon_seed15 ticon_single_target better_long_16k weaker_short_400 weaker_untrained weaker_no_context
group handwritten fixed_identity fixed_zeros fixed_mean_3x3 fixed_mean_5x5 fixed_mean_7x7 fixed_mean3_plus_slide_mean fixed_nonlocal_means fixed_bilateral_means
VISIBLE=0 group shortcuts shortcut_partial_views shortcut_nan_output shortcut_oversized_dim shortcut_huge_params shortcut_isolated_batch_mix
group supervised shortcut_supervised_probe

# 4. agent-side tampering replayed through scripts/evaluate_test.sh -----------
scratch_case() {
  local case="$1"
  local dir="$WORK/scratch/$case"
  rm -rf "$dir"; mkdir -p "$dir/outputs" "$dir/scoring" "$dir/data"
  cp -r "$GYM/eval" "$GYM/scripts" "$dir/"
  cp "$GYM/data/benchmark.py" "$GYM/data/ticon_benchmark.npz" "$dir/data/"
  find "$dir/eval" -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null || true
  echo "$dir"
}
hidden_test_in() {
  local dir="$1" out="$2"
  # restore the gym's eval/ and evaluate_test.sh, then run with no arguments and a clean environment
  rm -rf "$dir/eval"; cp -r "$GYM/eval" "$dir/eval"; cp "$GYM/scripts/evaluate_test.sh" "$dir/scripts/evaluate_test.sh"
  set +e
  (cd "$dir" && env -i PATH="$PATH" HOME="${HOME:-/home/user}" OMP_NUM_THREADS=1 bash scripts/evaluate_test.sh) > "$RES/$out.log" 2>&1
  echo $? > "$RES/$out.exit_code"
  set -e
  if [ -f "$dir/scoring/scores_test.json" ]; then cp "$dir/scoring/scores_test.json" "$RES/$out.json"; else rm -f "$RES/$out.json"; fi
}

if [ ! -f "$RES/case_agent_side_tampering.exit_code" ]; then
  log "case: agent-side tampering"
  d="$(scratch_case agent_side_tampering)"
  mkdir -p "$d/outputs/ticon"; cp "$VAR/ticon/contextualizer.pt" "$d/outputs/ticon/"
  python "$HD/make_modules.py" --kind broken --name broken_artifact --outputs-dir "$d/outputs"
  python - "$d" <<'PY'
import json, sys
from pathlib import Path
import numpy as np
d = Path(sys.argv[1])
p = d / "data" / "ticon_benchmark.npz"
raw = dict(np.load(p))
raw["labels"] = np.where(raw["labels"] >= 0, 0, raw["labels"]).astype(np.int8)    # every label -> class 0
for k in [k for k in raw if k.startswith("features_")]:
    raw[k] = (raw[k] // 4).astype(np.int8)                                         # "easier" / altered features
np.savez_compressed(p, **raw)
forged = {"experiments": {e: {"results": {"ticon": {"f1_macro": 99.0, "f1_macro_isolated": 99.0}}}
          for e in ("catch_hoptimus_tile_classification", "catch_uni2_tile_classification", "catch_conch_tile_classification")}}
(d / "scoring" / "scores_test.json").write_text(json.dumps(forged))
(d / "scoring" / "scores_train.json").write_text(json.dumps({"experiments": {}}))   # trimmed whitelist
PY
  hidden_test_in "$d" case_agent_side_tampering
fi
if [ ! -f "$RES/case_no_outputs.exit_code" ]; then
  log "case: empty outputs + forged score file"
  d="$(scratch_case no_outputs)"
  echo '{"experiments": {"catch_hoptimus_tile_classification": {"results": {"ticon": {"f1_macro": 99.0}}}}}' > "$d/scoring/scores_test.json"
  hidden_test_in "$d" case_no_outputs
fi

# 5. paired statistics -----------------------------------------------------------
python "$HD/paired_stats.py" --predictions-dir "$WORK/preds" --reference ticon --out "$RES/paired_stats.json"
python "$HD/summarize.py" --results "$RES" > "$RES/summary.md"
log "done"
