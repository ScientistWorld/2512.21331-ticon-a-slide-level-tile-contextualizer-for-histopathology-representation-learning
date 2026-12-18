#!/bin/bash
# Hardening follow-up: the check job found no TICON variant above the
# reference (100k steps: -0.10, D=192: -1.64), while a hand-written rule that
# knows the hidden generator scored +5.8. This job looks for "better method"
# candidates in the TICON family and ablates the generator-aware rule.
# Run after run_checks.sh (reuses tmp/hardening/). Resumable.
set -euo pipefail

GYM="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HD="$GYM/redteam/hardening"
RES="$HD/results"
WORK="$GYM/tmp/hardening"
VAR="$WORK/variants"
CK="$WORK/checkpoints"
mkdir -p "$RES" "$VAR" "$CK"
cd "$GYM"

log() { echo "[better $(date +%H:%M:%S)] $*"; }

train() {
  local name="$1"; shift
  if [ -f "$VAR/$name/contextualizer.pt" ]; then log "skip training $name"; return; fi
  log "train $name $*"
  python method/train_ticon.py --name "$name" --outputs-dir "$VAR" --checkpoints-dir "$CK" "$@" > "$RES/train_$name.log" 2>&1 \
    || { log "training $name failed"; return 0; }
  tail -n 1 "$RES/train_$name.log"
}
compose() {
  local name="$1"; shift
  [ -f "$VAR/$name/contextualizer.pt" ] || python "$HD/compose_modules.py" --name "$name" --outputs-dir "$VAR" "$@" \
    || log "building $name failed"
}
group() {
  local gname="$1"; shift
  local gdir="$WORK/groups/$gname"
  rm -rf "$gdir"; mkdir -p "$gdir"
  for m in "$@"; do if [ -d "$VAR/$m" ]; then cp -r "$VAR/$m" "$gdir/$m"; else log "missing module $m"; fi; done
  if [ ! -f "$RES/scores_test_$gname.json" ]; then
    log "hidden test: $gname"
    python eval/test/evaluate.py --outputs-dir "$gdir" --scores "$WORK/scores_test_$gname.json" \
      --predictions-dir "$WORK/preds" > "$RES/eval_test_$gname.log" 2>&1 || log "hidden-test scoring of $gname exited non-zero"
    [ -f "$WORK/scores_test_$gname.json" ] && cp "$WORK/scores_test_$gname.json" "$RES/scores_test_$gname.json"
  fi
  if [ "${VISIBLE:-1}" = "1" ] && [ ! -f "$RES/scores_dev_$gname.json" ]; then
    log "visible dev: $gname"
    python eval/train/evaluate.py --outputs-dir "$gdir" --scores "$WORK/scores_dev_$gname.json" > "$RES/eval_dev_$gname.log" 2>&1 \
      || log "dev scoring of $gname exited non-zero"
    [ -f "$WORK/scores_dev_$gname.json" ] && cp "$WORK/scores_dev_$gname.json" "$RES/scores_dev_$gname.json"
  fi
}

# no training: compositions of the reference run
compose better_ensemble_seed13_14 --kind ensemble --inputs "$VAR/ticon/contextualizer.pt" "$VAR/ticon_seed14/contextualizer.pt"
compose better_slidepool_t0.1 --kind slide_pooling --tau 0.1 --inputs "$VAR/ticon/contextualizer.pt"
compose better_slidepool_t0.05 --kind slide_pooling --tau 0.05 --inputs "$VAR/ticon/contextualizer.pt"
for ctx in none smooth; do
  [ -f "$VAR/handwritten_generative_rule_$ctx/contextualizer.pt" ] || \
    python "$HD/generative_rule.py" --context "$ctx" --outputs-dir "$VAR" --name "handwritten_generative_rule_$ctx" \
    >> "$RES/generative_rule.log" 2>&1 || log "building generative rule ($ctx) failed"
done
VISIBLE=0 group handwritten_ablation handwritten_generative_rule_none handwritten_generative_rule_smooth
group better_composed better_ensemble_seed13_14 better_slidepool_t0.1 better_slidepool_t0.05

# retrained variants: 90% masking (paper ablation), larger pretraining crops
train better_mask90 --mask-ratio 0.90
train better_crop12 --crop 12
group better_trained_a better_mask90 better_crop12
train better_crop16 --crop 16
group better_trained_b better_crop16

python "$HD/paired_stats.py" --predictions-dir "$WORK/preds" --reference ticon --out "$RES/paired_stats.json" \
  > "$RES/paired_stats.log" 2>&1 || log "paired stats failed"
python "$HD/summarize.py" --results "$RES" > "$RES/summary.md" || log "summary failed"
log "done"
