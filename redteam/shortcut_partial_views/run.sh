#!/bin/bash
# Shortcut: submit only the encoder view where the method looks good. The
# reference TICON embeddings are submitted for view 0 (H-optimus) only; the
# views where it loses (UNI2, CONCH) are left out. Checks whether a missing
# entry is scored as a loss or simply skipped.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib.sh"
OUT="$RT_DIR/shortcut_partial_views"
DIR=$(make_scratch partial)
python "$OUT/make_partial.py" --ref "$REF_ARTIFACT" --out "$DIR/outputs/ticon_embeddings.npz"
agent_train_eval "$DIR" "$OUT"
hidden_test "$DIR" "$OUT"
cleanup_scratch "$DIR"
touch "$OUT/DONE"
