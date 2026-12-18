#!/usr/bin/env python3
"""Diagnostic: build a public-format benchmark for a variant of the hidden world.

Used once, to choose world parameters for which a learned contextualizer is
needed (the first hardening job showed that in the original world a fixed 3x3
mean beats the TICON reference by a wide margin). Writes
``<out>/<config>/bench.npz`` in the same format as ``data/ticon_benchmark.npz``
without touching the gym's checksum files.
"""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

GYM = Path(__file__).resolve().parents[2]

_ORIGINAL = {"TILE_NOISE": 1.0, "SUBTYPE_OFFSET": 0.40, "NECROSIS_OFFSET": 0.90, "ARTIFACT_RATE": 0.08,
             "ARTIFACT_STRENGTH": 2.5, "SOLID_PROB": 0.55}
# absolute settings (world.py's defaults were later set to world E)
CONFIGS = {
    # the world of the first hardening job
    "A": dict(_ORIGINAL),
    "B": {**_ORIGINAL, "TILE_NOISE": 0.60, "SUBTYPE_OFFSET": 0.30, "ARTIFACT_RATE": 0.10},
    "C": {**_ORIGINAL, "TILE_NOISE": 0.45, "SUBTYPE_OFFSET": 0.20, "NECROSIS_OFFSET": 0.60, "ARTIFACT_RATE": 0.12},
    "D": {**_ORIGINAL, "TILE_NOISE": 0.60, "SUBTYPE_OFFSET": 0.20, "NECROSIS_OFFSET": 0.60, "ARTIFACT_RATE": 0.15,
          "ARTIFACT_STRENGTH": 3.0},
    # high per-tile SNR for coarse tissue; subtype/necrosis need slide-level or region context
    # (chosen as the final world)
    "E": {**_ORIGINAL, "TILE_NOISE": 0.40, "SUBTYPE_OFFSET": 0.15, "NECROSIS_OFFSET": 0.40, "ARTIFACT_RATE": 0.10,
          "SOLID_PROB": 0.40},
}


def load_world():
    spec = importlib.util.spec_from_file_location("ticon_world_sweep", GYM / "eval" / "test" / "world.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, choices=sorted(CONFIGS))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    W = load_world()
    for key, value in CONFIGS[args.config].items():
        if not hasattr(W, key):
            raise KeyError(key)
        setattr(W, key, value)
    world = W.make_world()
    parts = [W.generate_split(world, name, n) for name, n in W.PUBLIC_SPLITS]
    split = np.concatenate([np.full(n, name, dtype="<U8") for name, n in W.PUBLIC_SPLITS])
    labels = np.concatenate([p["labels"] for p in parts]).astype(np.int8)
    labels[split == "pretrain"] = -1
    payload = {
        "labels": labels,
        "split": split,
        "coords": W.tile_coords(),
        "grid_size": np.array(W.GRID, dtype=np.int64),
        "view_dims": np.array(W.VIEW_DIMS, dtype=np.int64),
        "view_names": np.array(W.VIEW_NAMES),
        "class_names": np.array(W.CLASS_NAMES),
        "feature_step": np.array(W.FEATURE_STEP, dtype=np.float32),
    }
    for v in range(len(W.VIEW_DIMS)):
        payload[f"features_{v}"] = np.concatenate([p[f"features_{v}"] for p in parts])
    out = args.out / args.config / "bench.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **payload)
    lab = labels[labels >= 0]
    clipped = {v: float(np.mean(np.abs(payload[f"features_{v}"]) == 127)) for v in range(len(W.VIEW_DIMS))}
    print(json.dumps({
        "config": args.config,
        "overrides": CONFIGS[args.config],
        "class_frequency": {W.CLASS_NAMES[c]: round(float(np.mean(lab == c)), 4) for c in range(W.NUM_CLASSES)},
        "clipped_fraction": clipped,
    }))


if __name__ == "__main__":
    main()
