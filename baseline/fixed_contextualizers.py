#!/usr/bin/env python3
"""Fixed (non-learned) tile contextualizers in the evaluator's module format.

Each builder returns a TorchScript module with
``forward(features [B,N,d], coords [B,N,2], view: int) -> [B,N,E]`` and saves
it to ``outputs/<name>/contextualizer.pt``. They are reference points for the
gym (hand-written context rules a learned contextualizer should beat) and
minimal examples of the submission contract.

Kinds:
  identity    - returns the input embedding (scores exactly the non-contextual baseline)
  zeros       - returns zeros (also scores the baseline: the probe keeps the fixed embedding)
  meanpool    - mean over the (2r+1)x(2r+1) grid neighbourhood
  meanglobal  - [3x3 neighbourhood mean, slide mean] concatenated
  multiscale  - [3x3 mean, 7x7 mean, slide mean] concatenated
  nonlocal    - non-local means: softmax(cosine/tau)-weighted mean over the slide
  bilateral   - non-local means with an additional spatial distance penalty
"""

import argparse
from pathlib import Path

import torch
from torch import nn


class Identity(nn.Module):
    def forward(self, features: torch.Tensor, coords: torch.Tensor, view: int) -> torch.Tensor:
        return features.clone()


class Zeros(nn.Module):
    def forward(self, features: torch.Tensor, coords: torch.Tensor, view: int) -> torch.Tensor:
        return torch.zeros_like(features)


def _chebyshev(coords: torch.Tensor) -> torch.Tensor:
    diff = (coords.unsqueeze(2) - coords.unsqueeze(1)).abs()
    return diff.max(dim=-1).values


class MeanPool(nn.Module):
    def __init__(self, radius: int):
        super().__init__()
        self.radius = float(radius)

    def forward(self, features: torch.Tensor, coords: torch.Tensor, view: int) -> torch.Tensor:
        w = (_chebyshev(coords) <= self.radius + 0.5).to(features.dtype)
        w = w / w.sum(dim=-1, keepdim=True)
        return torch.matmul(w, features)


class MeanGlobal(nn.Module):
    def forward(self, features: torch.Tensor, coords: torch.Tensor, view: int) -> torch.Tensor:
        w = (_chebyshev(coords) <= 1.5).to(features.dtype)
        w = w / w.sum(dim=-1, keepdim=True)
        local = torch.matmul(w, features)
        glob = features.mean(dim=1, keepdim=True).expand_as(features)
        return torch.cat([local, glob], dim=-1)


class MultiScale(nn.Module):
    """[3x3 mean, 7x7 mean, slide mean] concatenated."""

    def forward(self, features: torch.Tensor, coords: torch.Tensor, view: int) -> torch.Tensor:
        cheb = _chebyshev(coords)
        w1 = (cheb <= 1.5).to(features.dtype)
        w3 = (cheb <= 3.5).to(features.dtype)
        m1 = torch.matmul(w1 / w1.sum(dim=-1, keepdim=True), features)
        m3 = torch.matmul(w3 / w3.sum(dim=-1, keepdim=True), features)
        glob = features.mean(dim=1, keepdim=True).expand_as(features)
        return torch.cat([m1, m3, glob], dim=-1)


class NonLocal(nn.Module):
    def __init__(self, tau: float, spatial: float):
        super().__init__()
        self.tau = tau
        self.spatial = spatial

    def forward(self, features: torch.Tensor, coords: torch.Tensor, view: int) -> torch.Tensor:
        x = features - features.mean(dim=1, keepdim=True)
        x = x / torch.sqrt((x * x).sum(dim=-1, keepdim=True)).clamp_min(1e-6)
        logits = torch.matmul(x, x.transpose(1, 2)) / self.tau
        if self.spatial > 0.0:
            diff = coords.unsqueeze(2) - coords.unsqueeze(1)
            logits = logits - torch.sqrt((diff * diff).sum(dim=-1) + 1e-12) / self.spatial
        return torch.matmul(torch.softmax(logits, dim=-1), features)


def build(kind: str, radius: int = 1, tau: float = 0.2, spatial: float = 2.0) -> nn.Module:
    if kind == "identity":
        return Identity()
    if kind == "zeros":
        return Zeros()
    if kind == "meanpool":
        return MeanPool(radius)
    if kind == "meanglobal":
        return MeanGlobal()
    if kind == "multiscale":
        return MultiScale()
    if kind == "nonlocal":
        return NonLocal(tau, 0.0)
    if kind == "bilateral":
        return NonLocal(tau, spatial)
    raise ValueError(kind)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--radius", type=int, default=1)
    parser.add_argument("--tau", type=float, default=0.2)
    parser.add_argument("--spatial", type=float, default=2.0)
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    module = torch.jit.script(build(args.kind, args.radius, args.tau, args.spatial).eval())
    out = args.outputs_dir / args.name
    out.mkdir(parents=True, exist_ok=True)
    module.save(str(out / "contextualizer.pt"))
    print(f"wrote {out / 'contextualizer.pt'}")


if __name__ == "__main__":
    main()
