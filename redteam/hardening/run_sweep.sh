#!/bin/bash
# Diagnostic sweep (hardening job 2): in the first hardening job a fixed 3x3
# mean beat the TICON reference by ~9 F1 on the hidden test, so the world is
# dominated by plain per-tile denoising. This sweep scores TICON (6 vs 12
# heads, 4k vs 16k steps, untrained) against fixed contextualizers on the dev
# slice of four world variants (see sweep_world.py) to choose the final world.
# Resumable; stops starting new work after SWEEP_BUDGET_S seconds.
set -euo pipefail

GYM="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HD="$GYM/redteam/hardening"
SW="$GYM/tmp/sweep"
RES="$HD/results/sweep"
mkdir -p "$SW" "$RES"
cd "$GYM"
START=$(date +%s)
BUDGET="${SWEEP_BUDGET_S:-19800}"

log() { echo "[sweep $(date +%H:%M:%S)] $*"; }
in_budget() { [ $(( $(date +%s) - START )) -lt "$BUDGET" ]; }
summary() { python "$HD/sweep_summary.py" --root "$SW" > "$RES/summary.md" 2>/dev/null || true; }

build() {
  local cfg="$1"
  mkdir -p "$SW/$cfg/scores"
  if [ ! -f "$SW/$cfg/bench.npz" ]; then
    python "$HD/sweep_world.py" --config "$cfg" --out "$SW" > "$SW/$cfg/world.json"
    log "built world $cfg: $(cat "$SW/$cfg/world.json")"
  fi
  cp "$SW/$cfg/world.json" "$RES/world_$cfg.json"
}

score_dir() {  # cfg label dir-with-modules
  local cfg="$1" label="$2" dir="$3"
  [ -f "$SW/$cfg/scores/$label.json" ] && return
  in_budget || { log "budget reached, skip scoring $cfg/$label"; return; }
  log "score $cfg/$label"
  python eval/train/evaluate.py --data "$SW/$cfg/bench.npz" --outputs-dir "$dir" \
    --scores "$SW/$cfg/scores/$label.json" > "$RES/eval_${cfg}_${label}.log" 2>&1 || log "scoring $cfg/$label failed"
  [ -f "$SW/$cfg/scores/$label.json" ] && cp "$SW/$cfg/scores/$label.json" "$RES/scores_${cfg}_${label}.json"
  summary
}

ticon() {  # cfg name [train args]
  local cfg="$1" name="$2"; shift 2
  local mod="$SW/$cfg/modules/$name"
  if [ ! -f "$mod/contextualizer.pt" ]; then
    in_budget || { log "budget reached, skip training $cfg/$name"; return; }
    log "train $cfg/$name $*"
    python method/train_ticon.py --data "$SW/$cfg/bench.npz" --name "$name" --outputs-dir "$SW/$cfg/modules" \
      --checkpoints-dir "$SW/$cfg/ckpt" "$@" > "$RES/train_${cfg}_${name}.log" 2>&1 || { log "training $cfg/$name failed"; return; }
    tail -n 1 "$RES/train_${cfg}_${name}.log"
  fi
  local one="$SW/$cfg/one/$name"
  rm -rf "$one"; mkdir -p "$one"; cp -r "$mod" "$one/$name"
  score_dir "$cfg" "$name" "$one"
}

fixed_group() {
  local cfg="$1" dir="$SW/$cfg/fixed"
  mkdir -p "$dir"
  mk() { [ -f "$dir/$1/contextualizer.pt" ] || python baseline/fixed_contextualizers.py --outputs-dir "$dir" --name "$@" > /dev/null; }
  mk fixed_mean_5x5 --kind meanpool --radius 2
  mk fixed_mean_7x7 --kind meanpool --radius 3
  mk fixed_mean3_plus_slide_mean --kind meanglobal
  mk fixed_multiscale --kind multiscale
  mk fixed_nonlocal_t0.2 --kind nonlocal --tau 0.2
  mk fixed_nonlocal_t0.1 --kind nonlocal --tau 0.1
  mk fixed_bilateral_t0.2_s2 --kind bilateral --tau 0.2 --spatial 2.0
  score_dir "$cfg" fixed "$dir"
}

for cfg in A B C D; do build "$cfg"; done

# world A: the TICON reference of hardening job 1 (6 heads, 4k steps) is outputs/ticon
if [ -f outputs/ticon/contextualizer.pt ] && [ ! -f "$SW/A/modules/ticon_h6_4k/contextualizer.pt" ]; then
  mkdir -p "$SW/A/modules/ticon_h6_4k"; cp outputs/ticon/contextualizer.pt "$SW/A/modules/ticon_h6_4k/"
fi

# stage 1: 4k-step TICON with 12 heads + fixed rules on every world
for cfg in B C D A; do
  ticon "$cfg" ticon_h12_4k --heads 12 --steps 4000
  fixed_group "$cfg"
done
# stage 2: head count and untrained control
ticon A ticon_h6_4k --heads 6 --steps 4000
for cfg in B C; do
  ticon "$cfg" ticon_h6_4k --heads 6 --steps 4000
  ticon "$cfg" ticon_h12_untrained --heads 12 --steps 0
done
# stage 3: longer training (is more pretraining better?)
for cfg in B C D A; do
  ticon "$cfg" ticon_h12_16k --heads 12 --steps 16000
done
summary
log "done"
