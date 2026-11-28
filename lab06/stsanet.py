# -*- coding: utf-8 -*-
"""STSA-Net: spatial-temporal self-attention na szkieletach."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

_DEFAULT_T = 64
_DEFAULT_J = 17
_DEFAULT_D = 2
_DEFAULT_H = 128
_DEFAULT_CLASSES = 16
_DEFAULT_HEADS = 8
_DEFAULT_DROPOUT = 0.1
_DEFAULT_FFN = 4
_DEFAULT_BLOCKS = 2


@dataclass
class STSAConfig:
    t: int = _DEFAULT_T
    j: int = _DEFAULT_J
    d: int = _DEFAULT_D
    h: int = _DEFAULT_H
    num_classes: int = _DEFAULT_CLASSES
    num_heads: int = _DEFAULT_HEADS
    dropout: float = _DEFAULT_DROPOUT
    ffn_mult: int = _DEFAULT_FFN
    num_blocks: int = _DEFAULT_BLOCKS


class SpatialAttentionBlock(nn.Module):
    def __init__(self, h: int, num_heads: int, dropout: float):
        super().__init__()
        self.mha = nn.MultiheadAttention(h, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(h)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, return_weights: bool = False):
        b, t, j, h = x.shape
        xt = x.reshape(b * t, j, h)
        out, w = self.mha(xt, xt, xt, need_weights=return_weights)
        out = self.norm(self.dropout(out) + xt)
        out = out.reshape(b, t, j, h)
        return (out, w) if return_weights else out


class TemporalAttentionBlock(nn.Module):
    def __init__(self, h: int, num_heads: int, dropout: float):
        super().__init__()
        self.mha = nn.MultiheadAttention(h, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(h)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, return_weights: bool = False):
        b, t, j, h = x.shape
        xt = x.permute(0, 2, 1, 3).reshape(b * j, t, h)
        out, w = self.mha(xt, xt, xt, need_weights=return_weights)
        out = self.norm(self.dropout(out) + xt)
        out = out.reshape(b, j, t, h).permute(0, 2, 1, 3)
        return (out, w) if return_weights else out


class STSABlock(nn.Module):
    def __init__(self, h: int, num_heads: int, dropout: float, ffn_mult: int):
        super().__init__()
        self.s_attn = SpatialAttentionBlock(h, num_heads, dropout)
        self.t_attn = TemporalAttentionBlock(h, num_heads, dropout)
        self.ffn = nn.Sequential(
            nn.Linear(h, h * ffn_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h * ffn_mult, h),
            nn.Dropout(dropout),
        )
        self.final_norm = nn.LayerNorm(h)

    def forward(self, x: torch.Tensor, return_weights: bool = False):
        if return_weights:
            s, ws = self.s_attn(x, True)
            x = x + s
            t, wt = self.t_attn(x, True)
            x = x + t
        else:
            x = x + self.s_attn(x)
            x = x + self.t_attn(x)
        b, t, j, h = x.shape
        y = self.ffn(x.reshape(b * t * j, h)).reshape(b, t, j, h)
        x = self.final_norm(x + y)
        if return_weights:
            return x, (ws, wt)
        return x


class STSANet(nn.Module):
    def __init__(self, cfg: STSAConfig | None = None):
        super().__init__()
        cfg = cfg or STSAConfig()
        self.cfg = cfg
        self.embed = nn.Linear(cfg.d, cfg.h)
        self.pos_time = nn.Parameter(torch.randn(1, cfg.t, 1, cfg.h) * 0.02)
        self.pos_joint = nn.Parameter(torch.randn(1, 1, cfg.j, cfg.h) * 0.02)
        self.blocks = nn.ModuleList(
            STSABlock(cfg.h, cfg.num_heads, cfg.dropout, cfg.ffn_mult)
            for _ in range(cfg.num_blocks)
        )
        self.pool_norm = nn.LayerNorm(cfg.h)
        self.cls = nn.Linear(cfg.h, cfg.num_classes)

    def _from_ctv(self, x: torch.Tensor) -> torch.Tensor:
        """N,C,T,V -> N,T,J,D"""
        return x.permute(0, 2, 3, 1).contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4 and x.shape[-1] == self.cfg.j:
            x = self._from_ctv(x)
        x = self.embed(x) + self.pos_time + self.pos_joint
        for blk in self.blocks:
            x = blk(x)
        x = self.pool_norm(x)
        return self.cls(x.mean(dim=(1, 2)))

    def forward_with_attn(self, x: torch.Tensor) -> tuple[torch.Tensor, list]:
        if x.dim() == 4 and x.shape[-1] == self.cfg.j:
            x = self._from_ctv(x)
        x = self.embed(x) + self.pos_time + self.pos_joint
        weights = []
        for blk in self.blocks:
            x, w = blk(x, return_weights=True)
            weights.append(w)
        x = self.pool_norm(x)
        return self.cls(x.mean(dim=(1, 2))), weights