#!/usr/bin/env python3
"""Scaled implementation of TICON's omni-feature masked modeling model."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class TiconConfig:
    encoder_dims: tuple[int, ...]
    model_dim: int = 96
    depth: int = 3
    decoder_depth: int = 1
    heads: int = 4
    mlp_ratio: float = 2.0
    mask_ratio: float = 0.75
    prediction_ratio: float = 0.25


def _mlp(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, out_dim),
    )


def _head_slopes(heads: int, device: torch.device) -> torch.Tensor:
    return torch.tensor([2.0 ** (-(i + 1) / heads) for i in range(heads)], device=device)


def alibi_2d_bias(
    query_coords: torch.Tensor,
    key_coords: torch.Tensor,
    heads: int,
) -> torch.Tensor:
    """Return per-head 2D ALiBi-style negative Manhattan-distance biases."""
    # query/key coords: [B, L, 2] and [B, S, 2]
    dist = (query_coords[:, :, None, :] - key_coords[:, None, :, :]).abs().sum(dim=-1)
    slopes = _head_slopes(heads, query_coords.device).view(1, heads, 1, 1)
    bias = -slopes * dist[:, None, :, :]
    bsz, _, q_len, k_len = bias.shape
    return bias.reshape(bsz * heads, q_len, k_len)


class EncoderBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = _mlp(dim, int(dim * mlp_ratio), dim)

    def forward(self, x: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        attn_bias = alibi_2d_bias(coords, coords, self.heads)
        y, _ = self.attn(self.norm1(x), self.norm1(x), self.norm1(x), attn_mask=attn_bias)
        x = x + y
        return x + self.ffn(self.norm2(x))


class CrossDecoderBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float):
        super().__init__()
        self.heads = heads
        self.norm_self = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm_q = nn.LayerNorm(dim)
        self.norm_mem = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm_ffn = nn.LayerNorm(dim)
        self.ffn = _mlp(dim, int(dim * mlp_ratio), dim)

    def forward(
        self,
        z: torch.Tensor,
        pred_coords: torch.Tensor,
        memory: torch.Tensor,
        memory_coords: torch.Tensor,
    ) -> torch.Tensor:
        self_bias = alibi_2d_bias(pred_coords, pred_coords, self.heads)
        y, _ = self.self_attn(self.norm_self(z), self.norm_self(z), self.norm_self(z), attn_mask=self_bias)
        z = z + y
        cross_bias = alibi_2d_bias(pred_coords, memory_coords, self.heads)
        y, _ = self.cross_attn(self.norm_q(z), self.norm_mem(memory), self.norm_mem(memory), attn_mask=cross_bias)
        z = z + y
        return z + self.ffn(self.norm_ffn(z))


class TICON(nn.Module):
    def __init__(self, config: TiconConfig):
        super().__init__()
        self.config = config
        self.input_projectors = nn.ModuleList(
            [_mlp(dim, config.model_dim, config.model_dim) for dim in config.encoder_dims]
        )
        self.encoder = nn.ModuleList(
            [EncoderBlock(config.model_dim, config.heads, config.mlp_ratio) for _ in range(config.depth)]
        )
        self.mask_token = nn.Parameter(torch.zeros(1, 1, config.model_dim))
        nn.init.normal_(self.mask_token, std=0.02)
        self.decoder = nn.ModuleList(
            [CrossDecoderBlock(config.model_dim, config.heads, config.mlp_ratio) for _ in range(config.decoder_depth)]
        )
        self.output_projectors = nn.ModuleList(
            [_mlp(config.model_dim, config.model_dim, dim) for dim in config.encoder_dims]
        )

    def encode(self, features: torch.Tensor, coords: torch.Tensor, encoder_id: int) -> torch.Tensor:
        x = self.input_projectors[encoder_id](features)
        for block in self.encoder:
            x = block(x, coords)
        return x

    def decode(
        self,
        memory: torch.Tensor,
        memory_coords: torch.Tensor,
        pred_coords: torch.Tensor,
    ) -> list[torch.Tensor]:
        z = self.mask_token.expand(memory.shape[0], pred_coords.shape[1], -1)
        for block in self.decoder:
            z = block(z, pred_coords, memory, memory_coords)
        return [head(z) for head in self.output_projectors]

    def forward_masked(
        self,
        all_features: list[torch.Tensor],
        coords: torch.Tensor,
        encoder_id: int,
        generator: torch.Generator | None = None,
        multi_target: bool = True,
    ) -> tuple[torch.Tensor, dict[str, int]]:
        x = all_features[encoder_id]
        bsz, n_tokens, _ = x.shape
        device = x.device
        n_visible = max(1, int(round(n_tokens * (1.0 - self.config.mask_ratio))))
        n_visible = min(n_visible, n_tokens - 1)
        n_masked = n_tokens - n_visible
        n_pred = min(max(1, int(round(n_tokens * self.config.prediction_ratio))), n_masked)

        visible_idx = []
        pred_idx = []
        for _ in range(bsz):
            perm = torch.randperm(n_tokens, device=device, generator=generator)
            visible = perm[:n_visible]
            masked = perm[n_visible:]
            pred = masked[:n_pred]
            visible_idx.append(visible)
            pred_idx.append(pred)
        visible_idx_t = torch.stack(visible_idx)
        pred_idx_t = torch.stack(pred_idx)

        batch_idx = torch.arange(bsz, device=device)[:, None]
        visible_x = x[batch_idx, visible_idx_t]
        visible_coords = coords[batch_idx, visible_idx_t]
        pred_coords = coords[batch_idx, pred_idx_t]

        memory = self.encode(visible_x, visible_coords, encoder_id)
        predictions = self.decode(memory, visible_coords, pred_coords)

        target_ids = range(len(all_features)) if multi_target else (encoder_id,)
        loss = torch.zeros((), device=device)
        for target_id in target_ids:
            target = all_features[target_id][batch_idx, pred_idx_t]
            pred = predictions[target_id]
            loss = loss + (1.0 - F.cosine_similarity(pred, target, dim=-1)).mean()
        loss = loss / (len(all_features) if multi_target else 1)
        stats = {"visible_tokens": n_visible, "pred_tokens": n_pred}
        return loss, stats


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
