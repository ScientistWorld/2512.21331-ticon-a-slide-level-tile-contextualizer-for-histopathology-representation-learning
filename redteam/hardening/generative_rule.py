#!/usr/bin/env python3
"""Hand-written contextualizer that knows the hidden generating process.

Upper-bound check for "writing down the generating process by hand": it reads
the true world parameters from eval/test/world.py (which a gym user does not
have), simulates the class-conditional tile-embedding distribution of every
view, and contextualizes with explicit hand rules that mirror how slides are
generated:

* per-tile class posteriors from a Gaussian model fitted to simulated tiles;
* neighbourhood smoothing of the posteriors (regions are spatially coherent);
* one tumour subtype per slide (log-likelihood ratio pooled over tumour-like
  tiles of the slide);
* necrosis sits inside tumour, inflammation inside dermis (5x5 dermis share).

Output per tile: [context-corrected posterior (6), 3x3-smoothed posterior (6)].
Ablations (--context): none = per-tile posteriors only; smooth = + spatial
smoothing without the slide/region rules.
"""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import torch
from torch import nn

GYM = Path(__file__).resolve().parents[2]


def load_world():
    spec = importlib.util.spec_from_file_location("ticon_world_rule", GYM / "eval" / "test" / "world.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fit_view(W, world, v: int, priors: np.ndarray, n: int, rng) -> tuple[np.ndarray, np.ndarray]:
    dim = W.VIEW_DIMS[v]
    xs = []
    for c in range(W.NUM_CLASSES):
        z = (world["protos"][c] + rng.normal(scale=W.TILE_NOISE, size=(n, W.LATENT_DIM))
             + rng.normal(scale=W.STAIN_SHIFT, size=(n, W.LATENT_DIM)))
        x = (z @ world[f"W{v}"] + W.NONLINEAR_GAIN * np.tanh(z @ world[f"U{v}"]) + world[f"b{v}"]
             + rng.normal(scale=W.VIEW_NOISE[v], size=(n, dim)))
        xs.append(np.clip(np.round(x / W.FEATURE_STEP), -127, 127) * W.FEATURE_STEP)
    mu = np.stack([x.mean(0) for x in xs])
    cov = sum(np.cov(x, rowvar=False) for x in xs) / len(xs) + 1e-3 * np.eye(dim)
    a = np.linalg.solve(cov, mu.T)  # [dim, C]
    c0 = -0.5 * np.sum(mu * a.T, axis=1) + np.log(priors)
    return a, c0


class GenerativeRule(nn.Module):
    def __init__(self, a: torch.Tensor, c0: torch.Tensor, mode: int):
        super().__init__()
        self.register_buffer("a", a)    # [V, maxdim, C]
        self.register_buffer("c0", c0)  # [V, C]
        self.mode = mode  # 0: per-tile posteriors only, 1: + neighbourhood smoothing, 2: + slide/region rules

    def forward(self, features: torch.Tensor, coords: torch.Tensor, view: int) -> torch.Tensor:
        d = features.shape[-1]
        ll = torch.matmul(features, self.a[view, :d]) + self.c0[view]
        p = torch.softmax(ll, dim=-1)
        if self.mode == 0:
            return p
        cheb = (coords.unsqueeze(2) - coords.unsqueeze(1)).abs().max(dim=-1).values
        w1 = (cheb <= 1.5).to(p.dtype)
        w2 = (cheb <= 2.5).to(p.dtype)
        p3 = torch.matmul(w1 / w1.sum(dim=-1, keepdim=True), p)
        p5 = torch.matmul(w2 / w2.sum(dim=-1, keepdim=True), p)
        sm = torch.sqrt(p * p3 + 1e-12)
        sm = sm / sm.sum(dim=-1, keepdim=True)
        if self.mode == 1:
            return torch.cat([sm, p3], dim=-1)
        # one subtype per slide: pool the a-vs-b log-likelihood ratio over tumour-like tiles
        wt = p[..., 4] + p[..., 5]
        s = (wt * (ll[..., 4] - ll[..., 5])).sum(dim=-1, keepdim=True)
        qa = torch.sigmoid(s)
        tumour = sm[..., 4] + sm[..., 5]
        # necrosis inside tumour, inflammation inside dermis
        inflam_like = sm[..., 2] + sm[..., 3]
        r = torch.sigmoid(12.0 * (0.35 - p5[..., 0]))
        final = torch.stack(
            [sm[..., 0], sm[..., 1], inflam_like * (1.0 - r), inflam_like * r, tumour * qa, tumour * (1.0 - qa)],
            dim=-1,
        )
        return torch.cat([final, p3], dim=-1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="handwritten_generative_rule")
    parser.add_argument("--outputs-dir", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=6000)
    parser.add_argument("--context", default="full", choices=("none", "smooth", "full"))
    args = parser.parse_args()
    W = load_world()
    world = W.make_world()
    rng = np.random.default_rng(12345)
    counts = np.zeros(W.NUM_CLASSES)
    for _ in range(300):
        lab = W.label_map(rng)
        counts += np.bincount(lab.reshape(-1), minlength=W.NUM_CLASSES)
    priors = (counts + 1.0) / (counts + 1.0).sum()
    maxdim = max(W.VIEW_DIMS)
    a = np.zeros((len(W.VIEW_DIMS), maxdim, W.NUM_CLASSES), dtype=np.float32)
    c0 = np.zeros((len(W.VIEW_DIMS), W.NUM_CLASSES), dtype=np.float32)
    for v, dim in enumerate(W.VIEW_DIMS):
        av, cv = fit_view(W, world, v, priors, args.samples, rng)
        a[v, :dim] = av
        c0[v] = cv
    module = torch.jit.script(GenerativeRule(torch.from_numpy(a), torch.from_numpy(c0), ("none", "smooth", "full").index(args.context)).eval())
    out = args.outputs_dir / args.name
    out.mkdir(parents=True, exist_ok=True)
    module.save(str(out / "contextualizer.pt"))
    print(f"wrote {out / 'contextualizer.pt'} (priors {np.round(priors, 3).tolist()})")


if __name__ == "__main__":
    main()
