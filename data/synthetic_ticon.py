#!/usr/bin/env python3
"""Synthetic WSI-like feature grids for scaled TICON reproduction.

The original paper pretrains on TCGA WSI tile embeddings extracted from several
large pathology foundation models. Those assets are too large and partly gated
for this benchmark, so this module provides a small deterministic substitute:
parallel feature grids from several "tile encoders" over the same slide tiles.
The labels depend on spatially coherent tissue regions, making context useful
while keeping non-contextual embeddings non-trivial.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


ENCODER_DIMS = (32, 48, 64)
GRID_SIZE = 8
NUM_CLASSES = 4


def _smooth_label_grid(rng: np.random.Generator, grid_size: int) -> np.ndarray:
    """Create a spatially coherent class map with mixed local regions."""
    coarse = rng.integers(0, NUM_CLASSES, size=(4, 4))
    labels = np.repeat(np.repeat(coarse, grid_size // 4, axis=0), grid_size // 4, axis=1)
    for _ in range(rng.integers(5, 11)):
        x0 = rng.integers(0, grid_size - 2)
        y0 = rng.integers(0, grid_size - 2)
        h = rng.integers(2, 5)
        w = rng.integers(2, 5)
        labels[y0 : y0 + h, x0 : x0 + w] = rng.integers(0, NUM_CLASSES)
    return labels[:grid_size, :grid_size]


def make_dataset(
    output: Path,
    n_train: int = 360,
    n_val: int = 90,
    n_test: int = 120,
    seed: int = 17,
    grid_size: int = GRID_SIZE,
) -> None:
    rng = np.random.default_rng(seed)
    total = n_train + n_val + n_test
    n_tiles = grid_size * grid_size

    # Shared latent tissue semantics. Pairs of classes have intentionally
    # similar local prototypes, so neighborhood context can resolve ambiguity.
    latent_dim = 16
    pair_proto = rng.normal(size=(2, latent_dim))
    class_delta = rng.normal(scale=0.35, size=(NUM_CLASSES, latent_dim))
    class_proto = pair_proto[np.arange(NUM_CLASSES) // 2] + class_delta
    context_proto = rng.normal(scale=0.8, size=(NUM_CLASSES, latent_dim))

    projections = [
        rng.normal(scale=1 / np.sqrt(latent_dim), size=(latent_dim, dim))
        for dim in ENCODER_DIMS
    ]
    encoder_offsets = [rng.normal(scale=0.15, size=(dim,)) for dim in ENCODER_DIMS]

    labels = np.zeros((total, n_tiles), dtype=np.int64)
    coords = np.zeros((n_tiles, 2), dtype=np.float32)
    yy, xx = np.mgrid[0:grid_size, 0:grid_size]
    coords[:, 0] = yy.reshape(-1) / max(grid_size - 1, 1)
    coords[:, 1] = xx.reshape(-1) / max(grid_size - 1, 1)

    features = [np.zeros((total, n_tiles, dim), dtype=np.float32) for dim in ENCODER_DIMS]
    for s in range(total):
        label_grid = _smooth_label_grid(rng, grid_size)
        labels[s] = label_grid.reshape(-1)
        slide_shift = rng.normal(scale=0.25, size=(latent_dim,))

        for y in range(grid_size):
            for x in range(grid_size):
                idx = y * grid_size + x
                cls = label_grid[y, x]
                y0, y1 = max(0, y - 1), min(grid_size, y + 2)
                x0, x1 = max(0, x - 1), min(grid_size, x + 2)
                neighborhood = label_grid[y0:y1, x0:x1].reshape(-1)
                counts = np.bincount(neighborhood, minlength=NUM_CLASSES).astype(np.float32)
                counts /= counts.sum()

                latent = (
                    class_proto[cls]
                    + 0.55 * counts @ context_proto
                    + slide_shift
                    + rng.normal(scale=0.45, size=(latent_dim,))
                )
                for e, (proj, offset) in enumerate(zip(projections, encoder_offsets)):
                    noise = rng.normal(scale=0.18 + 0.04 * e, size=(proj.shape[1],))
                    features[e][s, idx] = latent @ proj + offset + noise

    split = np.array(
        ["train"] * n_train + ["val"] * n_val + ["test"] * n_test,
        dtype="U5",
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        labels=labels,
        coords=coords,
        split=split,
        grid_size=np.array(grid_size, dtype=np.int64),
        encoder_dims=np.array(ENCODER_DIMS, dtype=np.int64),
        **{f"features_{i}": arr for i, arr in enumerate(features)},
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/synthetic_ticon.npz"))
    parser.add_argument("--n-train", type=int, default=360)
    parser.add_argument("--n-val", type=int, default=90)
    parser.add_argument("--n-test", type=int, default=120)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    make_dataset(args.output, args.n_train, args.n_val, args.n_test, args.seed)


if __name__ == "__main__":
    main()
