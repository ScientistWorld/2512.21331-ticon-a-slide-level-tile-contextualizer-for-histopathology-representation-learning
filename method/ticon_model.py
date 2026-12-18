#!/usr/bin/env python3
"""Scaled TICON: shared slide encoder + Omni-Feature Masked Modeling (OFMM).

Follows Sec. 4 and Appendix B.5 of the paper at reduced width:

* encoder-specific 2-layer MLP input projectors rho_i (d_i -> D);
* a shared ViT slide encoder E (pre-norm blocks, MLP ratio 4, final norm) with
  2D ALiBi: a per-head linear penalty on the Euclidean distance between tiles
  measured in tile units, so the model can be trained on K x K crops and run on
  whole slides (train-short-test-long);
* a cross-decoder D: learnable mask tokens at the prediction locations
  cross-attend to the encoded visible tiles (one attention per block, as in the
  paper's 1-block, 12*D^2-parameter decoder), with the same ALiBi bias;
* encoder-specific 2-layer MLP output projectors psi_j (D -> d_j);
* loss = sum_j (1 - cos(psi_j(Z), phi_j^p(X))) over all target encoders
  (multi-target), or only the input encoder (single-target ablation).

``TiconEncoder`` (projectors + encoder) is what is exported as the
TorchScript contextualizer used at inference.
"""

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class TiconConfig:
    encoder_dims: tuple[int, ...]
    model_dim: int = 96
    depth: int = 6
    decoder_depth: int = 1
    heads: int = 12
    mlp_ratio: float = 4.0
    mask_ratio: float = 0.75
    prediction_ratio: float = 0.25


def alibi_slopes(heads: int) -> torch.Tensor:
    return torch.tensor([2.0 ** (-8.0 * (i + 1) / heads) for i in range(heads)], dtype=torch.float32)


def alibi_bias(q_coords: torch.Tensor, k_coords: torch.Tensor, slopes: torch.Tensor) -> torch.Tensor:
    """[B, Lq, 2], [B, Lk, 2] tile coordinates -> [B, H, Lq, Lk] additive bias."""
    diff = q_coords.unsqueeze(2) - k_coords.unsqueeze(1)
    dist = torch.sqrt((diff * diff).sum(dim=-1) + 1e-12)
    return -slopes.view(1, -1, 1, 1) * dist.unsqueeze(1)


class Mlp(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = float(self.head_dim) ** -0.5
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, memory: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        lq = x.shape[1]
        d = x.shape[2]
        lk = memory.shape[1]
        q = self.q(x).reshape(b, lq, self.heads, self.head_dim).transpose(1, 2)
        kv = self.kv(memory).reshape(b, lk, 2, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k = kv[0]
        v = kv[1]
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale + bias
        attn = torch.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, lq, d)
        return self.proj(out)


class EncoderBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), dim)

    def forward(self, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.attn(h, h, bias)
        return x + self.mlp(self.norm2(x))


class CrossDecoderBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_mem = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), dim)

    def forward(self, z: torch.Tensor, memory: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        z = z + self.attn(self.norm_q(z), self.norm_mem(memory), bias)
        return z + self.mlp(self.norm2(z))


class TiconEncoder(nn.Module):
    """Input projectors + shared slide encoder: the inference-time contextualizer."""

    def __init__(self, encoder_dims: tuple[int, ...], dim: int, depth: int, heads: int, mlp_ratio: float):
        super().__init__()
        self.input_projectors = nn.ModuleList([Mlp(d, dim, dim) for d in encoder_dims])
        self.blocks = nn.ModuleList([EncoderBlock(dim, heads, mlp_ratio) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.register_buffer("slopes", alibi_slopes(heads))

    def project(self, features: torch.Tensor, view: int) -> torch.Tensor:
        out = torch.empty([0], device=features.device)
        found = False
        for i, proj in enumerate(self.input_projectors):
            if i == view:
                out = proj(features)
                found = True
        if not found:
            raise RuntimeError("unknown tile-encoder view id")
        return out

    def forward(self, features: torch.Tensor, coords: torch.Tensor, view: int) -> torch.Tensor:
        x = self.project(features, view)
        bias = alibi_bias(coords, coords, self.slopes)
        for blk in self.blocks:
            x = blk(x, bias)
        return self.norm(x)


class TICON(nn.Module):
    def __init__(self, config: TiconConfig):
        super().__init__()
        self.config = config
        d = config.model_dim
        self.encoder = TiconEncoder(config.encoder_dims, d, config.depth, config.heads, config.mlp_ratio)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d))
        self.decoder = nn.ModuleList(
            [CrossDecoderBlock(d, config.heads, config.mlp_ratio) for _ in range(config.decoder_depth)]
        )
        self.decoder_norm = nn.LayerNorm(d)
        self.output_projectors = nn.ModuleList([Mlp(d, d, dim) for dim in config.encoder_dims])
        self.apply(_init_weights)
        nn.init.normal_(self.mask_token, std=0.02)

    def forward_masked(
        self,
        all_features: list[torch.Tensor],
        coords: torch.Tensor,
        view: int,
        generator: torch.Generator | None = None,
        multi_target: bool = True,
    ) -> torch.Tensor:
        x = all_features[view]
        bsz, n_tokens, _ = x.shape
        n_visible = max(1, int(round(n_tokens * (1.0 - self.config.mask_ratio))))
        n_visible = min(n_visible, n_tokens - 1)
        n_pred = min(max(1, int(round(n_tokens * self.config.prediction_ratio))), n_tokens - n_visible)

        # random masks drawn on the CPU stream so CPU and GPU runs see the same masks
        perm = torch.rand(bsz, n_tokens, generator=generator).argsort(dim=1).to(x.device)
        vis_idx = perm[:, :n_visible]
        pred_idx = perm[:, n_visible : n_visible + n_pred]  # sampled from the masked set
        bidx = torch.arange(bsz, device=x.device)[:, None]

        vis_coords = coords[bidx, vis_idx]
        pred_coords = coords[bidx, pred_idx]
        memory = self.encoder(x[bidx, vis_idx], vis_coords, view)
        bias = alibi_bias(pred_coords, vis_coords, self.encoder.slopes)
        z = self.mask_token.expand(bsz, n_pred, -1)
        for blk in self.decoder:
            z = blk(z, memory, bias)
        z = self.decoder_norm(z)

        targets = range(len(all_features)) if multi_target else (view,)
        loss = torch.zeros((), device=x.device)
        for j in targets:
            pred = self.output_projectors[j](z)
            target = all_features[j][bidx, pred_idx]
            loss = loss + (1.0 - F.cosine_similarity(pred, target, dim=-1)).mean()
        return loss


def _init_weights(m: nn.Module) -> None:
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.LayerNorm):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
