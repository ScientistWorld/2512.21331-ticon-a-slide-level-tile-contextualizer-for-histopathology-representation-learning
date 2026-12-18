#!/usr/bin/env python3
"""Pretrain scaled TICON with Omni-Feature Masked Modeling and export it.

Pretraining uses only the unlabelled ``pretrain`` slides of the public
artifact. Each iteration samples one input tile-encoder view (as in the
paper), random K x K crops of the 16 x 16 slides (train-short-test-long:
inference runs on whole slides), masks 75% of the crop tiles, predicts 25% of
the crop tiles from the visible ones, and reconstructs every view's
embeddings at those locations (multi-target cosine loss).

The trained input projectors + shared encoder are exported as a TorchScript
module ``outputs/<name>/contextualizer.pt`` with
``forward(features [B,N,d_view], coords [B,N,2], view: int) -> [B,N,D]``,
which is what the evaluators run.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT))

from data.benchmark import load_benchmark  # noqa: E402
from ticon_model import TICON, TiconConfig, count_parameters  # noqa: E402


def crop_batch(feats: list[torch.Tensor], slide_idx: torch.Tensor, oy: torch.Tensor, ox: torch.Tensor, k: int) -> list[torch.Tensor]:
    dev = feats[0].device
    ar = torch.arange(k)
    rows = (oy[:, None] + ar)[:, :, None].to(dev)
    cols = (ox[:, None] + ar)[:, None, :].to(dev)
    sidx = slide_idx[:, None, None].to(dev)
    return [f[sidx, rows, cols].reshape(slide_idx.shape[0], k * k, f.shape[-1]) for f in feats]


def grid_coords(k: int) -> torch.Tensor:
    yy, xx = torch.meshgrid(torch.arange(k), torch.arange(k), indexing="ij")
    return torch.stack([yy.reshape(-1), xx.reshape(-1)], dim=1).float()


def export_contextualizer(model: TICON, bench: dict, out_dir: Path) -> None:
    encoder = model.encoder.to("cpu").eval()
    scripted = torch.jit.script(encoder)
    coords = torch.from_numpy(bench["coords"]).unsqueeze(0)
    with torch.no_grad():
        for v, feats in enumerate(bench["features"]):
            x = torch.from_numpy(feats[:2])
            ref = encoder(x, coords.expand(2, -1, -1), v)
            got = scripted(x, coords.expand(2, -1, -1), v)
            if not torch.allclose(ref, got, atol=1e-4, rtol=1e-4):
                raise RuntimeError(f"TorchScript export mismatch on view {v}")
            one = scripted(x[:, :1], torch.zeros(2, 1, 2), v)
            if one.shape != (2, 1, ref.shape[-1]):
                raise RuntimeError("isolated-mode export check failed")
    out_dir.mkdir(parents=True, exist_ok=True)
    scripted.save(str(out_dir / "contextualizer.pt"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "ticon_benchmark.npz")
    parser.add_argument("--name", default="ticon")
    parser.add_argument("--outputs-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--checkpoints-dir", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--model-dim", type=int, default=96)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--decoder-depth", type=int, default=1)
    parser.add_argument("--heads", type=int, default=12)
    parser.add_argument("--mlp-ratio", type=float, default=4.0)
    parser.add_argument("--mask-ratio", type=float, default=0.75)
    parser.add_argument("--prediction-ratio", type=float, default=0.25)
    parser.add_argument("--crop", type=int, default=8)
    parser.add_argument("--pretrain-splits", default="pretrain")
    parser.add_argument("--single-target", action="store_true")
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--device", default="auto", help="auto (cuda if available), cpu or cuda")
    args = parser.parse_args()
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else
                          ("cpu" if args.device == "auto" else args.device))
    warmup = args.steps // 10 if args.warmup_steps is None else args.warmup_steps

    if os.environ.get("TICON_THREADS"):
        torch.set_num_threads(int(os.environ["TICON_THREADS"]))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.use_deterministic_algorithms(True, warn_only=True)

    bench = load_benchmark(args.data)
    g = bench["grid_size"]
    keep = np.isin(bench["split"], [s.strip() for s in args.pretrain_splits.split(",")])
    feats = [torch.from_numpy(f[keep]).reshape(int(keep.sum()), g, g, f.shape[-1]).to(device) for f in bench["features"]]
    n_slides = feats[0].shape[0]
    k = min(args.crop, g)

    config = TiconConfig(
        encoder_dims=bench["view_dims"],
        model_dim=args.model_dim,
        depth=args.depth,
        decoder_depth=args.decoder_depth,
        heads=args.heads,
        mlp_ratio=args.mlp_ratio,
        mask_ratio=args.mask_ratio,
        prediction_ratio=args.prediction_ratio,
    )
    model = TICON(config).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
    gen = torch.Generator().manual_seed(args.seed + 1000)  # CPU stream: same batches on any device
    coords = grid_coords(k).unsqueeze(0).expand(args.batch_size, -1, -1).to(device)
    n_views = len(feats)

    print(json.dumps({"pretrain_slides": n_slides, "crop": k, "params": count_parameters(model),
                      "encoder_params": count_parameters(model.encoder), "threads": torch.get_num_threads(),
                      "device": str(device)}), flush=True)
    history = []
    t0 = time.time()
    model.train()
    for step in range(args.steps):
        if step < warmup:
            lr = args.lr * (step + 1) / max(1, warmup)
        else:
            progress = (step - warmup) / max(1, args.steps - warmup)
            lr = args.lr * 0.5 * (1.0 + math.cos(math.pi * progress))
        for group in opt.param_groups:
            group["lr"] = lr
        view = int(torch.randint(n_views, (1,), generator=gen).item())
        slide_idx = torch.randint(n_slides, (args.batch_size,), generator=gen)
        oy = torch.randint(g - k + 1, (args.batch_size,), generator=gen)
        ox = torch.randint(g - k + 1, (args.batch_size,), generator=gen)
        batch = crop_batch(feats, slide_idx, oy, ox, k)
        loss = model.forward_masked(batch, coords, view, generator=gen, multi_target=not args.single_target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % args.log_every == 0 or step == args.steps - 1:
            rec = {"step": step, "loss": float(loss.detach()), "lr": lr, "elapsed_s": round(time.time() - t0, 1)}
            history.append(rec)
            print(json.dumps(rec), flush=True)

    args.checkpoints_dir.mkdir(parents=True, exist_ok=True)
    train_args = {k_: (str(v) if isinstance(v, Path) else v) for k_, v in vars(args).items()}
    train_args["warmup_steps"] = warmup
    train_args["device_used"] = str(device)
    model = model.to("cpu")
    torch.save(
        {"model": model.state_dict(), "config": config.__dict__, "history": history, "train_args": train_args},
        args.checkpoints_dir / f"{args.name}.pt",
    )
    out_dir = args.outputs_dir / args.name
    export_contextualizer(model, bench, out_dir)
    (out_dir / "train_args.json").write_text(json.dumps(train_args, indent=2) + "\n")
    print(json.dumps({"exported": str(out_dir / "contextualizer.pt"), "train_seconds": round(time.time() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
