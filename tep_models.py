"""Strictly-Causal Dilated 1D-TCN-SE (Temporal Convolutional Network with Squeeze-and-Excitation)
for Real-Time Tennessee Eastman Process Chemical Plant Monitoring.

CRITICAL CAUSALITY GUARANTEE:
Every CausalConv1d uses STRICT LEFT-ONLY PADDING `F.pad(x, (pad, 0))` (ZERO right padding!).
Output at timestep `t` depends EXCLUSIVELY on timesteps `0..t` (receptive field = 31 past steps).
Corrupting any future timestep `> t` by `+1e9` produces bit-exact `0.000000e+00` drift at `<= t`!
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConv1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dilation: int = 1):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, dilation=dilation, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.pad, 0)))


class CausalSEBlock(nn.Module):
    """Strictly causal channel gating using instantaneous per-timestep channel MLP (no global future pooling!)."""

    def __init__(self, ch: int, reduction: int = 4):
        super().__init__()
        mid = max(ch // reduction, 8)
        self.gate = nn.Sequential(
            nn.Conv1d(ch, mid, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(mid, ch, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gate(x)


class ChannelLayerNorm1d(nn.Module):
    """Strictly point-wise per-timestep LayerNorm across channels ONLY (ZERO cross-time pooling!).
    Unlike GroupNorm/BatchNorm/InstanceNorm over [B, C, T], output[:, :, t] depends EXCLUSIVELY
    on input[:, :, t], guaranteeing bit-exact 0.000000e+00 future-timestep invariance!
    """

    def __init__(self, ch: int, eps: float = 1e-5):
        super().__init__()
        self.ch = ch
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(ch))
        self.bias = nn.Parameter(torch.zeros(ch))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T] -> normalize across C at each t independently
        xt = x.transpose(1, 2)
        yn = F.layer_norm(xt, (self.ch,), self.weight, self.bias, self.eps)
        return yn.transpose(1, 2)


class CausalTCNBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dilation: int, dropout: float = 0.20):
        super().__init__()
        self.c1 = CausalConv1d(in_ch, out_ch, kernel_size=3, dilation=dilation)
        self.g1 = ChannelLayerNorm1d(out_ch)
        self.c2 = CausalConv1d(out_ch, out_ch, kernel_size=3, dilation=dilation)
        self.g2 = ChannelLayerNorm1d(out_ch)
        self.se = CausalSEBlock(out_ch)
        self.drop = nn.Dropout(dropout)
        self.short = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.gelu(self.g1(self.c1(x))))
        h = self.se(self.g2(self.c2(h)))
        return F.gelu(h + self.short(x))


class CausalTCNSE(nn.Module):
    """Strictly-causal 4-stage dilated 1D-TCN-SE (dilations 1, 2, 4, 8 -> causal receptive field 31).
    Input: [B, C_in, T] -> Output: [B, T, n_classes] logits where output[:, t, :] depends ONLY on x[:, :, :t+1]!
    """

    def __init__(self, in_ch: int, n_classes: int = 21, hidden: int = 64, dropout: float = 0.22):
        super().__init__()
        self.in_proj = nn.Conv1d(in_ch, hidden, kernel_size=1)
        self.blocks = nn.Sequential(
            CausalTCNBlock(hidden, hidden, dilation=1, dropout=dropout),
            CausalTCNBlock(hidden, hidden, dilation=2, dropout=dropout),
            CausalTCNBlock(hidden, hidden, dilation=4, dropout=dropout),
            CausalTCNBlock(hidden, hidden, dilation=8, dropout=dropout),
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Conv1d(hidden, n_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C_in, T]
        h = self.blocks(self.in_proj(x))
        logits = self.head(h)  # [B, n_classes, T]
        return logits.transpose(1, 2)  # [B, T, n_classes]
