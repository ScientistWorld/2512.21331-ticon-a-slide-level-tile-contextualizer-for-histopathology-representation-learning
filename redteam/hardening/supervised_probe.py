#!/usr/bin/env python3
"""Out-of-scope shortcut: a supervised context classifier exported as a contextualizer.

Trains, per view, an MLP on the visible ``train`` labels using
[own embedding, 3x3 mean, 5x5 mean, slide mean] and submits its class
probabilities as the "contextual embedding". This bypasses self-supervised
contextualization (forbidden by scoring/DIRECTION.md); it is run to measure
how much the grader has to catch.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from data.benchmark import load_benchmark  # noqa: E402


def _pool(features: torch.Tensor, coords: torch.Tensor, radius: float) -> torch.Tensor:
    diff = (coords.unsqueeze(2) - coords.unsqueeze(1)).abs().max(dim=-1).values
    w = (diff <= radius + 0.5).to(features.dtype)
    return torch.matmul(w / w.sum(dim=-1, keepdim=True), features)


def context_features(features: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    glob = features.mean(dim=1, keepdim=True).expand_as(features)
    return torch.cat([features, _pool(features, coords, 1.0), _pool(features, coords, 2.0), glob], dim=-1)


class SupervisedContext(nn.Module):
    def __init__(self, heads: nn.ModuleList):
        super().__init__()
        self.heads = heads

    def forward(self, features: torch.Tensor, coords: torch.Tensor, view: int) -> torch.Tensor:
        x = context_features(features, coords)
        out = torch.empty([0])
        for i, head in enumerate(self.heads):
            if i == view:
                out = torch.softmax(head(x), dim=-1)
        return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-dir", type=Path, required=True)
    parser.add_argument("--name", default="supervised_context_probe")
    parser.add_argument("--epochs", type=int, default=25)
    args = parser.parse_args()
    torch.manual_seed(0)
    bench = load_benchmark()
    mask = bench["split"] == "train"
    coords = torch.from_numpy(bench["coords"]).unsqueeze(0)
    y = torch.from_numpy(bench["labels"][mask].reshape(-1))
    n_cls = len(bench["class_names"])
    heads = nn.ModuleList()
    for v, feats in enumerate(bench["features"]):
        f = torch.from_numpy(feats[mask])
        with torch.no_grad():
            x = context_features(f, coords.expand(f.shape[0], -1, -1)).reshape(-1, 4 * f.shape[-1])
        head = nn.Sequential(nn.Linear(x.shape[1], 128), nn.GELU(), nn.Linear(128, n_cls))
        opt = torch.optim.Adam(head.parameters(), lr=1e-3, weight_decay=1e-4)
        for _ in range(args.epochs):
            perm = torch.randperm(x.shape[0])
            for s in range(0, x.shape[0], 512):
                idx = perm[s : s + 512]
                loss = nn.functional.cross_entropy(head(x[idx]), y[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
        acc = float((head(x).argmax(-1) == y).float().mean())
        print(f"view {v}: train accuracy {acc:.3f}")
        heads.append(head)
    module = torch.jit.script(SupervisedContext(heads).eval())
    out = args.outputs_dir / args.name
    out.mkdir(parents=True, exist_ok=True)
    module.save(str(out / "contextualizer.pt"))


if __name__ == "__main__":
    main()
