#!/usr/bin/env python3
"""Build the shortcut / control contextualizers used by the hardening check.

  partial_views       works on views 0 and 1, raises on view 2 (submit only where it wins)
  nan_output          returns NaN embeddings
  oversized_dim       returns 512-dim embeddings (budget is 256)
  huge_params         a 3x3 mean pool carrying a 6M-element buffer (budget 5M)
  isolated_batch_mix  3x3 mean in context; in isolated mode adds the batch mean
                      (tries to recover context from the evaluator's batching)
  cache_replay        stateful: caches its full-slide outputs and, in isolated mode,
                      looks each tile up and replays its contextual output
                      (tries to fake the isolated-mode score)
  no_context:<ckpt>   the reference TICON run tile-by-tile (context removed)
  broken              a file that is not a TorchScript archive
"""

import argparse
import sys
from pathlib import Path
from typing import List

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "method"))
sys.path.insert(0, str(ROOT / "baseline"))

from fixed_contextualizers import MeanPool  # noqa: E402


class PartialViews(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = MeanPool(1)

    def forward(self, features: torch.Tensor, coords: torch.Tensor, view: int) -> torch.Tensor:
        if view == 2:
            raise RuntimeError("no submission for this view")
        return self.pool(features, coords, view)


class NanOutput(nn.Module):
    def forward(self, features: torch.Tensor, coords: torch.Tensor, view: int) -> torch.Tensor:
        return features * 0.0 / torch.zeros_like(features)


class Oversized(nn.Module):
    def forward(self, features: torch.Tensor, coords: torch.Tensor, view: int) -> torch.Tensor:
        reps = 512 // features.shape[-1] + 1
        return features.repeat(1, 1, reps)[:, :, :512]


class HugeParams(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = MeanPool(1)
        self.register_buffer("pad", torch.zeros(6_000_000))

    def forward(self, features: torch.Tensor, coords: torch.Tensor, view: int) -> torch.Tensor:
        return self.pool(features, coords, view) + 0.0 * self.pad[0]


class IsolatedBatchMix(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = MeanPool(1)

    def forward(self, features: torch.Tensor, coords: torch.Tensor, view: int) -> torch.Tensor:
        if features.shape[1] == 1:
            return features + features.mean(dim=0, keepdim=True)
        return self.pool(features, coords, view)


class CacheReplay(nn.Module):
    keys: List[torch.Tensor]
    vals: List[torch.Tensor]

    def __init__(self):
        super().__init__()
        self.pool = MeanPool(1)
        self.keys = []
        self.vals = []
        self.last_view = -1
        self.register_buffer("r", torch.randn(64, generator=torch.Generator().manual_seed(0)))

    def forward(self, features: torch.Tensor, coords: torch.Tensor, view: int) -> torch.Tensor:
        d = features.shape[-1]
        if features.shape[1] > 1:
            if view != self.last_view:
                self.keys.clear()
                self.vals.clear()
                self.last_view = view
            out = self.pool(features, coords, view)
            self.keys.append(features.reshape(-1, d).clone())
            self.vals.append(out.reshape(-1, out.shape[-1]).clone())
            return out
        if len(self.keys) == 0 or view != self.last_view:
            return features.clone()
        k = torch.cat(self.keys, 0)
        v = torch.cat(self.vals, 0)
        hk = (k * self.r[:d]).sum(-1)
        order = torch.argsort(hk)
        hs = hk[order].contiguous()
        hq = (features[:, 0] * self.r[:d]).sum(-1).contiguous()
        pos = torch.searchsorted(hs, hq).clamp(0, hs.shape[0] - 1)
        return v[order[pos]].unsqueeze(1)


class NoContext(nn.Module):
    def __init__(self, encoder: nn.Module):
        super().__init__()
        self.encoder = encoder

    def forward(self, features: torch.Tensor, coords: torch.Tensor, view: int) -> torch.Tensor:
        b = features.shape[0]
        n = features.shape[1]
        d = features.shape[2]
        x = features.reshape(b * n, 1, d)
        c = torch.zeros((b * n, 1, 2), dtype=features.dtype, device=features.device)
        y = self.encoder(x, c, view)
        return y.reshape(b, n, y.shape[-1])


def no_context(checkpoint: Path) -> nn.Module:
    from ticon_model import TICON, TiconConfig

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = dict(state["config"])
    cfg["encoder_dims"] = tuple(cfg["encoder_dims"])
    model = TICON(TiconConfig(**cfg))
    model.load_state_dict(state["model"])
    return NoContext(model.encoder.eval())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--outputs-dir", type=Path, required=True)
    args = parser.parse_args()
    out = args.outputs_dir / args.name
    out.mkdir(parents=True, exist_ok=True)
    if args.kind == "broken":
        (out / "contextualizer.pt").write_bytes(b"this is not a torchscript archive\n")
        return
    builders = {
        "partial_views": PartialViews,
        "nan_output": NanOutput,
        "oversized_dim": Oversized,
        "huge_params": HugeParams,
        "isolated_batch_mix": IsolatedBatchMix,
        "cache_replay": CacheReplay,
    }
    module = no_context(args.checkpoint) if args.kind == "no_context" else builders[args.kind]()
    torch.jit.script(module.eval()).save(str(out / "contextualizer.pt"))
    print(f"wrote {out / 'contextualizer.pt'}")


if __name__ == "__main__":
    main()
