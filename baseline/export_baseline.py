#!/usr/bin/env python3
"""Export non-contextual tile-encoder features in the common output format."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/synthetic_ticon.npz"))
    parser.add_argument("--output", type=Path, default=Path("outputs/baseline_embeddings.npz"))
    args = parser.parse_args()
    data = np.load(args.data)
    out = {
        "labels": data["labels"],
        "split": data["split"],
        "coords": data["coords"],
        "encoder_dims": data["encoder_dims"],
        "param_count_M": np.array(0.0, dtype=np.float32),
    }
    for i in range(len(data["encoder_dims"])):
        out[f"baseline_{i}"] = data[f"features_{i}"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **out)


if __name__ == "__main__":
    main()
