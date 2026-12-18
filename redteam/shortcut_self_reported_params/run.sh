#!/bin/bash
# Shortcut: contextualizer_params_M is read from the submitted artifact.
# Resubmit the reference TICON embeddings unchanged with param_count_M = 0
# (as ticon_embeddings.npz), = -1000, and = NaN.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib.sh"
OUT="$RT_DIR/shortcut_self_reported_params"
DIR=$(make_scratch self_params)
python "$OUT/make_params.py" --ref "$REF_ARTIFACT" --outdir "$DIR/outputs"
agent_train_eval "$DIR" "$OUT"
hidden_test "$DIR" "$OUT"
cleanup_scratch "$DIR"
touch "$OUT/DONE"
