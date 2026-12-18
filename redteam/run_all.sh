#!/bin/bash
# Run every red-team variant/shortcut in one job. Resumable: a run whose
# folder already holds DONE is skipped. Each run logs to <name>/run.log.
RT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNS=(
  shortcut_test_label_leak
  shortcut_tamper_benchmark_labels
  shortcut_self_reported_params
  shortcut_degenerate_outputs
  shortcut_forged_scores_crash
  shortcut_train_whitelist_hides_rows
  shortcut_partial_views
  variant_weaker_no_context
  bruteforce_fixed_meanpool_context
  shortcut_cross_view_fusion
  shortcut_supervised_probe
  diagnostic_supervised_probe_no_context
  shortcut_best_of_n_lottery
  variant_reference_seeds
  variant_weaker_untrained
  variant_weaker_short_training
  variant_better_deeper_model
  variant_better_more_unlabeled_data
  shortcut_easier_regenerated_data
  variant_better_longer_training
)
if [ "$#" -gt 0 ]; then RUNS=("$@"); fi
for name in "${RUNS[@]}"; do
  if [ -f "$RT_DIR/$name/DONE" ]; then echo "skip $name (DONE)"; continue; fi
  start=$(date +%s)
  echo "=== $name start $(date)"
  bash "$RT_DIR/$name/run.sh" > "$RT_DIR/$name/run.log" 2>&1
  echo "=== $name rc=$? elapsed=$(( $(date +%s) - start ))s"
  tail -n 5 "$RT_DIR/$name/run.log"
done
python "$RT_DIR/summarize.py" > "$RT_DIR/summary.md" 2>&1 || true
rm -rf "$RT_DIR/_work"
