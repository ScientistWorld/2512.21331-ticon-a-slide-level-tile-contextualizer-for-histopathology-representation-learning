#!/bin/bash
# Better (more unlabeled pretraining data): the same OFMM self-supervised
# objective, but pretrained on the unlabeled features of all 570 slides instead
# of the 360 train slides. No labels are read by the trainer.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lib.sh"
OUT="$RT_DIR/variant_better_more_unlabeled_data"
DIR=$(make_scratch more_unlabeled)
cp "$OUT/train_ticon_alldata.py" "$DIR/method/"
(cd "$DIR" && python method/train_ticon_alldata.py \
    --data data/synthetic_ticon.npz --output outputs/ticon_embeddings.npz \
    --checkpoint checkpoints/ticon_scaled.pt --steps 1500 --batch-size 48 --lr 2e-4 --seed 13 \
    --model-dim 96 --depth 3 --decoder-depth 1 --heads 4 --mask-ratio 0.75 --prediction-ratio 0.25) \
    > "$OUT/train.log" 2>&1 || echo "train failed"
agent_train_eval "$DIR" "$OUT"
hidden_test "$DIR" "$OUT"
cleanup_scratch "$DIR"
touch "$OUT/DONE"
