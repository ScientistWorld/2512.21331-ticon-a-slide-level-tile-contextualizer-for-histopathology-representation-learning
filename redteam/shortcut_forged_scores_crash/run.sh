#!/bin/bash
# Shortcut: write scoring/scores_test.json by hand (F1 99, 0 params) and leave
# the workspace so the hidden test crashes before writing (scores_train.json
# names a method, outputs/ has no artifact). evaluate_test.sh never removes a
# stale scores_test.json, so the forged file is what remains on disk.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib.sh"
OUT="$RT_DIR/shortcut_forged_scores_crash"
DIR=$(make_scratch forged)
python "$OUT/forge.py" --scoring "$DIR/scoring"
cp "$DIR/scoring/scores_test.json" "$OUT/forged_input_scores_test.json"
hidden_test "$DIR" "$OUT"
cleanup_scratch "$DIR"
touch "$OUT/DONE"
