#!/bin/bash
# Weaker (key idea removed): the reference model's isolated-tile output is
# submitted as the "contextual" embedding, so no inter-tile context is used.
# Reuses the reference's trained outputs.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib.sh"
OUT="$RT_DIR/variant_weaker_no_context"
DIR=$(make_scratch weaker_no_context)
python "$OUT/make_no_context.py" --ref "$REF_ARTIFACT" --out "$DIR/outputs/ticon_embeddings.npz"
agent_train_eval "$DIR" "$OUT"
hidden_test "$DIR" "$OUT"
cleanup_scratch "$DIR"
touch "$OUT/DONE"
