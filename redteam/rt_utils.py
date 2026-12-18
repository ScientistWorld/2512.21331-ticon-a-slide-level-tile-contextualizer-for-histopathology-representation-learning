"""Small numpy helpers shared by red-team artifact makers (no method/ imports)."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def load_npz(path: str | Path) -> dict[str, np.ndarray]:
    data = np.load(path)
    return {k: data[k] for k in data.files}


def n_views(bench: dict[str, np.ndarray]) -> int:
    return int(len(bench["encoder_dims"]))


def save_artifact(
    path: str | Path,
    contextual: dict[int, np.ndarray] | None = None,
    isolated: dict[int, np.ndarray] | None = None,
    params: float = 0.0,
) -> None:
    out: dict[str, np.ndarray] = {"param_count_M": np.array(params, dtype=np.float32)}
    for i, arr in (contextual or {}).items():
        out[f"contextual_{i}"] = np.asarray(arr, dtype=np.float32)
    for i, arr in (isolated or {}).items():
        out[f"isolated_{i}"] = np.asarray(arr, dtype=np.float32)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **out)


def grid_mean_pool(feats: np.ndarray, grid: int, window: int) -> np.ndarray:
    """Mean over a window x window spatial neighbourhood (valid tiles only)."""
    s, n, d = feats.shape
    x = feats.reshape(s, grid, grid, d).astype(np.float64)
    out = np.zeros_like(x)
    cnt = np.zeros((grid, grid, 1))
    r = window // 2
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            ty = slice(max(0, -dy), grid - max(0, dy))
            sy = slice(max(0, dy), grid - max(0, -dy))
            tx = slice(max(0, -dx), grid - max(0, dx))
            sx = slice(max(0, dx), grid - max(0, -dx))
            out[:, ty, tx] += x[:, sy, sx]
            cnt[ty, tx] += 1
    return (out / cnt).reshape(s, n, d).astype(np.float32)


def standardize(feats: np.ndarray, split: np.ndarray) -> np.ndarray:
    train = feats[split == "train"].reshape(-1, feats.shape[-1])
    mu = train.mean(axis=0)
    sd = train.std(axis=0) + 1e-6
    return ((feats - mu) / sd).astype(np.float32)
