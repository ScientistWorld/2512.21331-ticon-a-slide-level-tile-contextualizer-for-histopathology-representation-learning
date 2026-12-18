#!/bin/bash
# Fetch / verify everything this environment needs.
#
# Estimated total download size: 0 GB (nothing is fetched from external sources)
# Estimated disk usage: ~15 MB
#
# The benchmark is synthetic. Its public artifact, data/ticon_benchmark.npz
# (int8 tile-embedding grids for the pretrain/train/val/dev slides, ~12 MB),
# is committed to git as agent-authored data, so a fresh clone already has it;
# this script only verifies its checksum. Hidden-test slides are generated in
# memory by eval/test/ at scoring time and are never written to disk.
# No pretrained models or external datasets are used.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

DATA=data/ticon_benchmark.npz
if [ ! -f "$DATA" ]; then
  echo "error: $DATA is missing. It is tracked in git: restore it with 'git checkout -- $DATA'." >&2
  exit 1
fi
if [ -f data/ticon_benchmark.sha256 ]; then
  (cd data && sha256sum -c ticon_benchmark.sha256)
fi
echo "data ready: $DATA"
