#!/usr/bin/env python3
"""Loader for the public benchmark artifact ``data/ticon_benchmark.npz``.

The artifact holds 16x16 slide grids of tile embeddings seen through three
fixed tile-encoder views (int8-quantised; multiply by ``feature_step``), the
tile labels of the labelled splits, and each slide's split:

* ``pretrain`` (360 slides, unlabelled; labels are -1) - for self-supervised
  representation learning;
* ``train`` (100) / ``val`` (40) - labelled slides used by the fixed k-NN
  probe (fit / choice of k);
* ``dev`` (120) - labelled slides on which ``scripts/evaluate_train.sh``
  reports scores.

The hidden test scores on fresh slides from the same distribution that are
not in this file.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

DEFAULT_PATH = Path(__file__).with_name("ticon_benchmark.npz")


def load_benchmark(path: Path | str = DEFAULT_PATH) -> dict:
    """Return float32 features per view, labels, split names and tile coords."""
    raw = np.load(Path(path))
    step = np.float32(raw["feature_step"])
    n_views = len(raw["view_dims"])
    return {
        "features": [raw[f"features_{v}"].astype(np.float32) * step for v in range(n_views)],
        "labels": raw["labels"].astype(np.int64),
        "split": raw["split"],
        "coords": raw["coords"].astype(np.float32),
        "grid_size": int(raw["grid_size"]),
        "view_dims": tuple(int(d) for d in raw["view_dims"]),
        "view_names": tuple(str(n) for n in raw["view_names"]),
        "class_names": tuple(str(n) for n in raw["class_names"]),
    }
