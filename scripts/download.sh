#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0 GB
# Estimated disk usage after generation: <1 GB
#
# This reproduction uses deterministic synthetic feature grids, so there are
# no external dataset or model downloads. The generated file is reproducible
# from tracked code and is regenerated here when absent.

set -e

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [ ! -f data/synthetic_ticon.npz ]; then
  python data/synthetic_ticon.py --output data/synthetic_ticon.npz
fi
