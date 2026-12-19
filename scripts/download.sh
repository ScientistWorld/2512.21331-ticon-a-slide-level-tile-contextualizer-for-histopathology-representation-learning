#!/bin/bash
# Fetch / verify everything this environment needs.
#
# Estimated total download size: 0 GB (nothing is fetched from external sources)
# Estimated disk usage: ~15 MB
#
# The benchmark is synthetic. Its public artifact, data/ticon_benchmark.npz
# (int8 tile-embedding grids for the pretrain/train/val/dev slides, ~10 MB),
# is committed to git as agent-authored data, so a fresh clone already has it;
# this script restores it if missing (git, else a deterministic rebuild) and
# verifies its checksum. Hidden-test slides are generated in
# memory by eval/test/ at scoring time and are never written to disk.
# No pretrained models or external datasets are used.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

DATA=data/ticon_benchmark.npz
if [ ! -f "$DATA" ]; then
  # tracked in git: restore it from the repository if possible ...
  git checkout -- "$DATA" 2>/dev/null || true
fi
if [ ! -f "$DATA" ] && [ -f eval/test/world.py ]; then
  # ... otherwise rebuild it deterministically from the benchmark builder
  # (written to a scratch path, then verified against the committed checksum)
  mkdir -p tmp/rebuild
  python eval/test/world.py --build-public tmp/rebuild/ticon_benchmark.npz > tmp/rebuild/build.log
  mv tmp/rebuild/ticon_benchmark.npz "$DATA"
fi
if [ ! -f "$DATA" ]; then
  echo "error: $DATA is missing and could not be restored ('git checkout -- $DATA')." >&2
  exit 1
fi
if [ -f data/ticon_benchmark.sha256 ]; then
  (cd data && sha256sum -c ticon_benchmark.sha256)
fi
echo "data ready: $DATA"
