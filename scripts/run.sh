#!/bin/bash
# Compute-job entry point for the current reproduction.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

mkdir -p outputs checkpoints scoring
rm -f scoring/scores.json scoring/scores_train.json scoring/scores_test.json

# Regenerate both paper-method artifacts inside the container so scores do not
# depend on ignored local outputs.
STEPS="${STEPS:-1500}" \
SINGLE_TARGET_STEPS="${SINGLE_TARGET_STEPS:-1500}" \
  bash scripts/reproduce.sh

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
