#!/bin/bash
# Compute-job entry point for lightweight scoring-contract validation.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

mkdir -p scoring
rm -f scoring/scores.json scoring/scores_train.json scoring/scores_test.json

bash scripts/evaluate.sh outputs/ticon_embeddings.npz

CONTEXTUAL_NAME=ticon_ind_contextual \
ISOLATED_NAME=__skip__ \
MERGE_FLAG=1 \
BASELINE_FLAG=0 \
  bash scripts/evaluate.sh outputs/ticon_single_target_embeddings.npz

python validate.py --compare

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh

python - <<'PY'
import json
from pathlib import Path

train = json.loads(Path("scoring/scores_train.json").read_text())
test = json.loads(Path("scoring/scores_test.json").read_text())
canonical = json.loads(Path("scoring/scores.json").read_text())

missing = sorted(set(canonical["experiments"]) - set(train["experiments"]))
missing += sorted(set(canonical["experiments"]) - set(test["experiments"]))
if missing:
    raise SystemExit(f"Missing split scores for experiments: {missing}")

for experiment in sorted(canonical["experiments"]):
    train_methods = set(train["experiments"][experiment]["results"])
    test_methods = set(test["experiments"][experiment]["results"])
    if train_methods != test_methods:
        raise SystemExit(
            f"Train/test method mismatch for {experiment}: "
            f"train={sorted(train_methods)} test={sorted(test_methods)}"
        )
PY
