"""Input-size alignment for patch-based optical encoders."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchAlignedPad(nn.Module):
    """Pad the input to a multiple of patch_size to preserve texture without resizing."""

    def __init__(self, input_size: int = 100, target_size: int = 112,
                 patch_size: int = 14):
        super().__init__()
        self.input_size = input_size
        self.target_size = target_size
        assert target_size % patch_size == 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] == self.target_size:
            return x
        pad = (self.target_size - self.input_size) // 2
        return F.pad(x, (pad, pad, pad, pad), mode="reflect")
