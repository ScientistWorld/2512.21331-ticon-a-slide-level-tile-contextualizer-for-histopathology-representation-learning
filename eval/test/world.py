#!/usr/bin/env python3
"""Benchmark world for the tile-contextualization gym (held by the hidden test).

This module is the only place that knows how slides are generated. It builds
16x16 slide grids of tile embeddings seen through three synthetic "tile
encoder" views, with tile labels that are frequently ambiguous from a tile's
own embedding and recoverable from slide context:

* tissue regions at several spatial scales (large dermis/tumour regions, thin
  epidermis bands along a slide edge, small inflammatory foci, necrotic cores
  inside solid tumours, scattered infiltrative tumour nests);
* two tumour subtypes whose local appearance differs only slightly, while
  every tumour tile in a slide shares the slide's subtype;
* necrosis that resembles inflammation locally but sits inside tumour;
* imaging artefacts that wipe most of a tile's tissue signal (the tile keeps
  its tissue label), and a per-slide stain shift shared by all tiles.

The public artifact ``data/ticon_benchmark.npz`` is produced once from this
module (``--build-public``) and committed. The hidden test regenerates its own
probe-fit, probe-validation and test slides in memory from split seeds that
appear nowhere else, so neither the test labels nor anything that can
regenerate them leaves ``eval/test/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

GRID = 16
LATENT_DIM = 16
VIEW_DIMS = (32, 32, 16)
VIEW_NOISE = (0.40, 0.60, 0.50)
VIEW_NAMES = ("hoptimus_like", "uni2_like", "conch_like")
CLASS_NAMES = ("dermis", "epidermis", "inflammation", "necrosis", "tumor_a", "tumor_b")
NUM_CLASSES = len(CLASS_NAMES)
FEATURE_STEP = 0.05  # int8 quantisation step shared by every split

WORLD_SEED = 682_041_337
FAMILY_SCALE = 1.30
NECROSIS_OFFSET = 0.40
SUBTYPE_OFFSET = 0.15
TILE_NOISE = 0.40
STAIN_SHIFT = 0.20
ARTIFACT_RATE = 0.10
ARTIFACT_STRENGTH = 2.5
NONLINEAR_GAIN = 0.5
SOLID_PROB = 0.40  # fraction of slides with a solid (vs infiltrative) tumour

SPLIT_CODES = {
    "pretrain": 11,
    "train": 12,
    "val": 13,
    "dev": 14,
    "hidden_train": 9101,
    "hidden_val": 9102,
    "hidden_test": 9103,
}
PUBLIC_SPLITS = (("pretrain", 360), ("train", 100), ("val", 40), ("dev", 120))
HIDDEN_SPLITS = (("hidden_train", 100), ("hidden_val", 40), ("hidden_test", 200))

_CHECKSUM_FILE = Path(__file__).with_name("world_checksum.txt")


def make_world() -> dict[str, np.ndarray]:
    rng = np.random.default_rng([WORLD_SEED, 0])
    basis, _ = np.linalg.qr(rng.normal(size=(LATENT_DIM, LATENT_DIM)))
    a, b, c = FAMILY_SCALE, NECROSIS_OFFSET, SUBTYPE_OFFSET
    protos = np.zeros((NUM_CLASSES, LATENT_DIM))
    protos[0] = a * basis[:, 0]
    protos[1] = a * basis[:, 1]
    protos[2] = a * basis[:, 2]
    protos[3] = a * basis[:, 2] + b * basis[:, 3]
    tumor = a * basis[:, 4]
    protos[4] = tumor + c * basis[:, 5]
    protos[5] = tumor - c * basis[:, 5]
    world: dict[str, np.ndarray] = {
        "protos": protos,
        "artifact": ARTIFACT_STRENGTH * basis[:, 6],
    }
    for v, dim in enumerate(VIEW_DIMS):
        world[f"W{v}"] = rng.normal(size=(LATENT_DIM, dim)) / np.sqrt(LATENT_DIM)
        world[f"U{v}"] = rng.normal(size=(LATENT_DIM, dim)) / np.sqrt(LATENT_DIM)
        world[f"b{v}"] = rng.normal(scale=0.3, size=(dim,))
    return world


def world_checksum(world: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for key in sorted(world):
        h.update(key.encode())
        h.update(np.ascontiguousarray(np.round(world[key], 10)).tobytes())
    return h.hexdigest()


def verify_world(world: dict[str, np.ndarray]) -> None:
    """Fail loudly if this numpy/LAPACK build would produce a different world."""
    if not _CHECKSUM_FILE.exists():
        return
    expected = _CHECKSUM_FILE.read_text().strip()
    got = world_checksum(world)
    if expected and got != expected:
        raise RuntimeError(
            f"benchmark world checksum mismatch ({got} != {expected}); the numeric "
            "environment differs from the one that built data/ticon_benchmark.npz"
        )


def _dilate(mask: np.ndarray) -> np.ndarray:
    out = mask.copy()
    out[1:, :] |= mask[:-1, :]
    out[:-1, :] |= mask[1:, :]
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    return out


_STEPS = ((0, 1), (1, 0), (0, -1), (-1, 0))


def _grow(rng: np.random.Generator, start: tuple[int, int], size: int, allowed: np.ndarray | None) -> list[tuple[int, int]]:
    cells = [start]
    attempts = 0
    while len(cells) < size and attempts < 40:
        attempts += 1
        py, px = cells[int(rng.integers(len(cells)))]
        dy, dx = _STEPS[int(rng.integers(4))]
        ny = min(max(py + dy, 0), GRID - 1)
        nx = min(max(px + dx, 0), GRID - 1)
        if (ny, nx) in cells:
            continue
        if allowed is not None and not allowed[ny, nx]:
            continue
        cells.append((ny, nx))
    return cells


def label_map(rng: np.random.Generator) -> np.ndarray:
    g = GRID
    lab = np.zeros((g, g), dtype=np.int64)
    yy, xx = np.mgrid[0:g, 0:g]

    epi = np.zeros((g, g), dtype=bool)
    if rng.random() < 0.8:
        side = int(rng.integers(4))
        depth = (yy, g - 1 - yy, xx, g - 1 - xx)[side]
        along = (xx, xx, yy, yy)[side]
        walk = np.cumsum(rng.normal(scale=0.6, size=g))
        thick = np.clip(np.round(1.6 + walk - walk.mean()), 1, 3).astype(np.int64)
        epi = depth < thick[along]
        lab[epi] = 1

    tumor_cls = 4 + int(rng.integers(2))
    tumor = np.zeros((g, g), dtype=bool)
    necrosis = np.zeros((g, g), dtype=bool)
    if rng.random() < SOLID_PROB:  # solid growth pattern
        for _ in range(int(rng.integers(1, 3))):
            cy, cx = rng.uniform(3.0, g - 4.0, size=2)
            ry, rx = rng.uniform(2.2, 4.8, size=2)
            theta = rng.uniform(0.0, np.pi)
            dy, dx = yy - cy, xx - cx
            u = (dy * np.cos(theta) + dx * np.sin(theta)) / ry
            w = (-dy * np.sin(theta) + dx * np.cos(theta)) / rx
            r2 = u * u + w * w + rng.normal(scale=0.12, size=(g, g))
            blob = r2 <= 1.0
            tumor |= blob
            if min(ry, rx) >= 2.6 and rng.random() < 0.9:
                necrosis |= blob & (r2 <= 0.40)
    else:  # infiltrative nests
        for _ in range(int(rng.integers(6, 15))):
            y0, x0 = (int(v) for v in rng.integers(0, g, size=2))
            for cy, cx in _grow(rng, (y0, x0), int(rng.integers(1, 5)), None):
                tumor[cy, cx] = True
    tumor &= ~epi
    necrosis &= tumor
    lab[tumor] = tumor_cls
    lab[necrosis] = 3

    for _ in range(int(rng.integers(2, 6))):
        dermis = lab == 0
        if not dermis.any():
            break
        near = dermis & _dilate(tumor)
        pool = near if (near.any() and rng.random() < 0.6) else dermis
        ys, xs = np.nonzero(pool)
        i = int(rng.integers(len(ys)))
        for cy, cx in _grow(rng, (int(ys[i]), int(xs[i])), int(rng.integers(2, 8)), dermis):
            lab[cy, cx] = 2
    return lab


def generate_slide(world: dict[str, np.ndarray], rng: np.random.Generator) -> tuple[np.ndarray, list[np.ndarray]]:
    labels = label_map(rng).reshape(-1)
    n = labels.shape[0]
    shift = rng.normal(scale=STAIN_SHIFT, size=(LATENT_DIM,))
    z = world["protos"][labels] + rng.normal(scale=TILE_NOISE, size=(n, LATENT_DIM)) + shift
    artifact = rng.random(n) < ARTIFACT_RATE
    if artifact.any():
        z[artifact] = (
            0.3 * world["protos"][labels[artifact]]
            + world["artifact"]
            + shift
            + rng.normal(scale=TILE_NOISE, size=(int(artifact.sum()), LATENT_DIM))
        )
    views = []
    for v, dim in enumerate(VIEW_DIMS):
        x = (
            z @ world[f"W{v}"]
            + NONLINEAR_GAIN * np.tanh(z @ world[f"U{v}"])
            + world[f"b{v}"]
            + rng.normal(scale=VIEW_NOISE[v], size=(n, dim))
        )
        views.append(np.clip(np.round(x / FEATURE_STEP), -127, 127).astype(np.int8))
    return labels.astype(np.int8), views


def generate_split(world: dict[str, np.ndarray], split: str, n_slides: int) -> dict[str, np.ndarray]:
    code = SPLIT_CODES[split]
    labels = np.zeros((n_slides, GRID * GRID), dtype=np.int8)
    feats = [np.zeros((n_slides, GRID * GRID, d), dtype=np.int8) for d in VIEW_DIMS]
    for s in range(n_slides):
        rng = np.random.default_rng([WORLD_SEED, code, s])
        lab, views = generate_slide(world, rng)
        labels[s] = lab
        for v in range(len(VIEW_DIMS)):
            feats[v][s] = views[v]
    out = {"labels": labels}
    for v in range(len(VIEW_DIMS)):
        out[f"features_{v}"] = feats[v]
    return out


def tile_coords() -> np.ndarray:
    yy, xx = np.mgrid[0:GRID, 0:GRID]
    return np.stack([yy.reshape(-1), xx.reshape(-1)], axis=1).astype(np.int16)


def build_public(output: Path) -> None:
    world = make_world()
    parts = [generate_split(world, name, n) for name, n in PUBLIC_SPLITS]
    split = np.concatenate([np.full(n, name, dtype="<U8") for name, n in PUBLIC_SPLITS])
    labels = np.concatenate([p["labels"] for p in parts]).astype(np.int8)
    labels[split == "pretrain"] = -1  # the pretraining pool is unlabelled
    payload = {
        "labels": labels,
        "split": split,
        "coords": tile_coords(),
        "grid_size": np.array(GRID, dtype=np.int64),
        "view_dims": np.array(VIEW_DIMS, dtype=np.int64),
        "view_names": np.array(VIEW_NAMES),
        "class_names": np.array(CLASS_NAMES),
        "feature_step": np.array(FEATURE_STEP, dtype=np.float32),
    }
    for v in range(len(VIEW_DIMS)):
        payload[f"features_{v}"] = np.concatenate([p[f"features_{v}"] for p in parts])
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **payload)
    _CHECKSUM_FILE.write_text(world_checksum(world) + "\n")
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(".sha256").write_text(f"{digest}  {output.name}\n")
    stats = {
        "slides": {name: n for name, n in PUBLIC_SPLITS},
        "class_frequency": {
            CLASS_NAMES[c]: float(np.mean(labels[labels >= 0] == c)) for c in range(NUM_CLASSES)
        },
        "bytes": output.stat().st_size,
        "world_checksum": world_checksum(world),
    }
    print(json.dumps(stats, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-public", type=Path, default=None)
    args = parser.parse_args()
    if args.build_public is not None:
        build_public(args.build_public)


if __name__ == "__main__":
    main()
