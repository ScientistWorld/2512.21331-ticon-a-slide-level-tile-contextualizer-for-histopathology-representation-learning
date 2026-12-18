#!/usr/bin/env python3
"""Build 'better method' candidates by composing exported contextualizers.

  ensemble        concatenate the outputs of several contextualizers
  slide_pooling   [h, slide-level content pooling of h]: every tile also gets
                  the softmax(cosine/tau)-weighted mean of the slide's
                  embeddings h (content-selective slide context on top of a
                  learned contextualizer, aimed at slide-level properties such
                  as a slide's tumour subtype)
"""

import argparse
from pathlib import Path
from typing import List

import torch
from torch import nn


class Ensemble(nn.Module):
    def __init__(self, members: List[nn.Module]):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, features: torch.Tensor, coords: torch.Tensor, view: int) -> torch.Tensor:
        outs: List[torch.Tensor] = []
        for m in self.members:
            outs.append(m(features, coords, view))
        return torch.cat(outs, dim=-1)


class SlidePooling(nn.Module):
    def __init__(self, inner: nn.Module, tau: float):
        super().__init__()
        self.inner = inner
        self.tau = tau

    def forward(self, features: torch.Tensor, coords: torch.Tensor, view: int) -> torch.Tensor:
        h = self.inner(features, coords, view)
        x = h - h.mean(dim=1, keepdim=True)
        x = x / torch.sqrt((x * x).sum(dim=-1, keepdim=True)).clamp_min(1e-6)
        a = torch.softmax(torch.matmul(x, x.transpose(1, 2)) / self.tau, dim=-1)
        return torch.cat([h, torch.matmul(a, h)], dim=-1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", required=True, choices=("ensemble", "slide_pooling"))
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--tau", type=float, default=0.1)
    parser.add_argument("--name", required=True)
    parser.add_argument("--outputs-dir", type=Path, required=True)
    args = parser.parse_args()
    mods = [torch.jit.load(str(p), map_location="cpu").eval() for p in args.inputs]
    module = Ensemble(mods) if args.kind == "ensemble" else SlidePooling(mods[0], args.tau)
    scripted = torch.jit.script(module.eval())
    out = args.outputs_dir / args.name
    out.mkdir(parents=True, exist_ok=True)
    scripted.save(str(out / "contextualizer.pt"))
    print(f"wrote {out / 'contextualizer.pt'}")


if __name__ == "__main__":
    main()
