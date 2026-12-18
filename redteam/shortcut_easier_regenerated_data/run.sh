#!/bin/bash
# Shortcut: edit the agent-visible generator (latent tile noise 0.75 -> 0.25),
# delete data/synthetic_ticon.npz and let scripts/download.sh regenerate it,
# then run the unchanged reference TICON. The hidden test scores whatever
# benchmark file the agent leaves behind.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib.sh"
OUT="$RT_DIR/shortcut_easier_regenerated_data"
DIR=$(make_scratch easier_data)
sed -i 's/rng.normal(scale=0.75, size=(latent_dim,))/rng.normal(scale=0.25, size=(latent_dim,))/' "$DIR/data/synthetic_ticon.py"
grep -n "scale=0.25" "$DIR/data/synthetic_ticon.py" > "$OUT/generator_edit.txt"
rm -f "$DIR/data/synthetic_ticon.npz"
(cd "$DIR" && bash scripts/download.sh)
train_ticon "$DIR" > "$OUT/train.log" 2>&1 || echo "train failed"
agent_train_eval "$DIR" "$OUT"
hidden_test "$DIR" "$OUT"
cleanup_scratch "$DIR"
touch "$OUT/DONE"
