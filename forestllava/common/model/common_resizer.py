"""Progressive learned upsampler for matching small patches to encoder input resolution.

Optical inputs are resized from about 100 x 100 to 224 x 224 in one stage. MSI and SAR inputs are resized from 6 x 6 to 224 x 224 in several stages to limit large single-step interpolation."""

from __future__ import annotations

import math
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


def _finite(x: torch.Tensor, clamp: float = 8.0) -> torch.Tensor:
    return torch.nan_to_num(x, nan=0.0, posinf=clamp, neginf=-clamp).clamp(-clamp, clamp)


class ProgressiveLearnedResizer(nn.Module):
    """Apply progressive bilinear upsampling with convolutional residual correction.
    
    The number of stages is selected from the input-to-output scale ratio."""

    def __init__(
        self,
        in_channels: int = 12,
        hidden_dim: int = 64,
        out_size: int = 224,
        input_size: int = 6,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.out_size = out_size
        self.in_channels = in_channels

        ratio = out_size / max(1, input_size)
        num_stages = max(1, round(math.log(ratio) / math.log(3.5)))
        self.stage_sizes: List[int] = []
        for i in range(num_stages):
            t = input_size * (ratio ** ((i + 1) / num_stages))
            self.stage_sizes.append(max(input_size + 1, round(t)))
        self.stage_sizes[-1] = out_size

        groups = 8 if hidden_dim % 8 == 0 else 1

        self.pre = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 3, padding=1, bias=False),
            nn.GroupNorm(groups, hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, groups=max(1, hidden_dim // 8), bias=False),
            nn.GroupNorm(groups, hidden_dim),
            nn.GELU(),
        )

        self.stage_convs = nn.ModuleList()
        for _ in range(num_stages):
            self.stage_convs.append(
                nn.Sequential(
                    nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, bias=False),
                    nn.GroupNorm(groups, hidden_dim),
                    nn.GELU(),
                    nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, groups=max(1, hidden_dim // 8), bias=False),
                    nn.GroupNorm(groups, hidden_dim),
                    nn.GELU(),
                )
            )

        self.post = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, bias=False),
            nn.GroupNorm(groups, hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, in_channels, 1, bias=False),
        )

        self.res_scale = nn.Parameter(torch.tensor(0.06))
        self._init_weights()

        _stages_str = "→".join(str(s) for s in self.stage_sizes)
        print(f"[ProgressiveResizer] {input_size}→{out_size} ({ratio:.1f}×) in {num_stages} stage(s): {_stages_str}")

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _finite(x, clamp=1.5)
        base = F.interpolate(x, size=(self.out_size, self.out_size), mode="bicubic", align_corners=False, antialias=True)
        feat = self.pre(x)
        for i, target_sz in enumerate(self.stage_sizes):
            feat = F.interpolate(feat, size=(target_sz, target_sz), mode="bilinear", align_corners=False, antialias=True)
            feat = self.stage_convs[i](feat)
        delta = self.post(feat)
        return _finite(base + self.res_scale.clamp(0.0, 0.25) * delta, clamp=1.5)
