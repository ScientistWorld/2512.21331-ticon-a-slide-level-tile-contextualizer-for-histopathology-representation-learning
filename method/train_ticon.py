#!/usr/bin/env python3
"""Train scaled TICON with omni-feature masked modeling and export embeddings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ticon_model import TICON, TiconConfig, count_parameters


class FeatureGridDataset(Dataset):
    def __init__(self, npz_path: Path, split: str):
        data = np.load(npz_path)
        mask = data["split"] == split
        self.labels = torch.from_numpy(data["labels"][mask]).long()
        self.coords = torch.from_numpy(data["coords"]).float()
        self.features = [
            torch.from_numpy(data[f"features_{i}"][mask]).float()
            for i in range(len(data["encoder_dims"]))
        ]

    def __len__(self) -> int:
        return self.labels.shape[0]

    def __getitem__(self, idx: int):
        return tuple(feat[idx] for feat in self.features), self.labels[idx]


def collate(batch):
    n_encoders = len(batch[0][0])
    features = [torch.stack([item[0][i] for item in batch]) for i in range(n_encoders)]
    labels = torch.stack([item[1] for item in batch])
    return features, labels


def load_encoder_dims(npz_path: Path) -> tuple[int, ...]:
    return tuple(int(x) for x in np.load(npz_path)["encoder_dims"])


@torch.no_grad()
def export_embeddings(model: TICON, npz_path: Path, output_path: Path, device: torch.device) -> None:
    model.eval()
    data = np.load(npz_path)
    coords_single = torch.from_numpy(data["coords"]).float().to(device)
    coords = coords_single.unsqueeze(0)
    out = {
        "labels": data["labels"],
        "split": data["split"],
        "coords": data["coords"],
        "encoder_dims": data["encoder_dims"],
        "param_count_M": np.array(count_parameters(model) / 1_000_000, dtype=np.float32),
    }
    for i in range(len(data["encoder_dims"])):
        feats = torch.from_numpy(data[f"features_{i}"]).float()
        contextual = []
        isolated = []
        for start in range(0, feats.shape[0], 32):
            batch = feats[start : start + 32].to(device)
            batch_coords = coords.expand(batch.shape[0], -1, -1)
            ctx = model.encode(batch, batch_coords, i)
            contextual.append(ctx.cpu().numpy())
            iso_tiles = []
            for tile in range(batch.shape[1]):
                one = batch[:, tile : tile + 1]
                one_coords = batch_coords[:, tile : tile + 1]
                iso_tiles.append(model.encode(one, one_coords, i).cpu().numpy())
            isolated.append(np.concatenate(iso_tiles, axis=1))
        out[f"baseline_{i}"] = feats.numpy().astype(np.float32)
        out[f"contextual_{i}"] = np.concatenate(contextual, axis=0).astype(np.float32)
        out[f"isolated_{i}"] = np.concatenate(isolated, axis=0).astype(np.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/synthetic_ticon.npz"))
    parser.add_argument("--output", type=Path, default=Path("outputs/ticon_embeddings.npz"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/ticon_scaled.pt"))
    parser.add_argument("--steps", type=int, default=700)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--model-dim", type=int, default=96)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--decoder-depth", type=int, default=1)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--mask-ratio", type=float, default=0.75)
    parser.add_argument("--prediction-ratio", type=float, default=0.25)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--single-target", action="store_true")
    args = parser.parse_args()
    warmup_steps = args.steps // 10 if args.warmup_steps is None else args.warmup_steps

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = FeatureGridDataset(args.data, "train")
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate, drop_last=True)
    dims = load_encoder_dims(args.data)
    config = TiconConfig(
        encoder_dims=dims,
        model_dim=args.model_dim,
        depth=args.depth,
        decoder_depth=args.decoder_depth,
        heads=args.heads,
        mask_ratio=args.mask_ratio,
        prediction_ratio=args.prediction_ratio,
    )
    model = TICON(config).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05)

    coords = train_ds.coords.unsqueeze(0).to(device)
    rng = torch.Generator(device=device)
    rng.manual_seed(args.seed + 1000)
    history = []
    step = 0
    while step < args.steps:
        for features, _labels in loader:
            if warmup_steps > 0:
                lr = args.lr * min(1.0, (step + 1) / warmup_steps)
                for group in opt.param_groups:
                    group["lr"] = lr
            features = [x.to(device) for x in features]
            batch_coords = coords.expand(features[0].shape[0], -1, -1)
            encoder_id = int(torch.randint(len(features), (1,), generator=rng, device=device).item())
            loss, stats = model.forward_masked(
                features,
                batch_coords,
                encoder_id,
                generator=rng,
                multi_target=not args.single_target,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step % 50 == 0 or step == args.steps - 1:
                record = {
                    "step": step,
                    "loss": float(loss.detach().cpu()),
                    "lr": float(opt.param_groups[0]["lr"]),
                    **stats,
                }
                print(json.dumps(record), flush=True)
                history.append(record)
            step += 1
            if step >= args.steps:
                break

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    train_args = vars(args).copy()
    train_args["warmup_steps"] = warmup_steps
    torch.save(
        {"model": model.state_dict(), "config": config.__dict__, "history": history, "train_args": train_args},
        args.checkpoint,
    )
    export_embeddings(model, args.data, args.output, device)


if __name__ == "__main__":
    main()
