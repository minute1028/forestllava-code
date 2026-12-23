"""Weak center-aware priors for point-labeled tiny remote-sensing patches.

These modules are training-time regularizers. They do not force center pooling
at inference and do not inject geographic auxiliary variables.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


def _center_edge_drop_probs(
    grid_h: int,
    grid_w: int,
    max_drop_prob: float,
    center_drop_prob: float,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    yy, xx = torch.meshgrid(torch.arange(grid_h, device=device), torch.arange(grid_w, device=device), indexing="ij")
    cy = (grid_h - 1) / 2.0
    cx = (grid_w - 1) / 2.0
    dist = torch.sqrt((yy.float() - cy) ** 2 + (xx.float() - cx) ** 2)
    edge = dist / dist.max().clamp_min(1.0)
    probs = center_drop_prob + (max_drop_prob - center_drop_prob) * edge
    return probs.clamp(0.0, 0.8).to(dtype=dtype)


class CenterAwareTokenDropout(nn.Module):
    """Drop edge tokens more often than center tokens during training only."""

    def __init__(
        self,
        grid_size: int,
        max_drop_prob: float = 0.12,
        center_drop_prob: float = 0.0,
        has_cls_token: bool = False,
    ):
        super().__init__()
        self.grid_size = int(grid_size)
        self.max_drop_prob = float(max_drop_prob)
        self.center_drop_prob = float(center_drop_prob)
        self.has_cls_token = bool(has_cls_token)

    def forward(self, tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if (not self.training) or self.max_drop_prob <= 0.0:
            return tokens, tokens.new_tensor(0.0)

        prefix = tokens[:, :1] if self.has_cls_token else None
        patch_tokens = tokens[:, 1:] if self.has_cls_token else tokens
        expected = self.grid_size * self.grid_size
        if patch_tokens.size(1) != expected:
            return tokens, tokens.new_tensor(0.0)

        probs = _center_edge_drop_probs(
            self.grid_size,
            self.grid_size,
            self.max_drop_prob,
            self.center_drop_prob,
            patch_tokens.device,
            patch_tokens.dtype,
        ).reshape(1, expected, 1)
        keep_prob = (1.0 - probs).clamp_min(0.05)
        keep = (torch.rand(patch_tokens.size(0), expected, 1, device=patch_tokens.device) < keep_prob).to(patch_tokens.dtype)
        patch_tokens = patch_tokens * keep / keep_prob
        dropped = 1.0 - keep.mean()

        if prefix is not None:
            return torch.cat([prefix, patch_tokens], dim=1), dropped.detach()
        return patch_tokens, dropped.detach()


class CenterAwareSpatialDropout(nn.Module):
    """Drop edge pixels more often than center pixels during training only."""

    def __init__(self, max_drop_prob: float = 0.10, center_drop_prob: float = 0.0):
        super().__init__()
        self.max_drop_prob = float(max_drop_prob)
        self.center_drop_prob = float(center_drop_prob)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if (not self.training) or self.max_drop_prob <= 0.0:
            return x, x.new_tensor(0.0)
        h, w = x.shape[-2:]
        probs = _center_edge_drop_probs(h, w, self.max_drop_prob, self.center_drop_prob, x.device, x.dtype).view(1, 1, h, w)
        keep_prob = (1.0 - probs).clamp_min(0.05)
        keep = (torch.rand(x.size(0), 1, h, w, device=x.device) < keep_prob).to(x.dtype)
        return x * keep / keep_prob, (1.0 - keep.mean()).detach()


class CenterAwareTokenPooling(nn.Module):
    """Content-aware token pooling with a weak center bias.

    This is a small residual signal for point-labeled remote-sensing patches:
    the full encoder global feature remains the anchor, while center-weighted
    token evidence can be added by the caller with a bounded scale.
    """

    def __init__(
        self,
        token_dim: int,
        out_dim: int,
        grid_size: int,
        strength_init: float = 0.25,
    ):
        super().__init__()
        self.grid_size = int(grid_size)
        self.content_score = nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, 1))
        self.proj = nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, out_dim))
        self.center_strength = nn.Parameter(torch.tensor(float(strength_init)))
        yy, xx = torch.meshgrid(torch.arange(self.grid_size), torch.arange(self.grid_size), indexing="ij")
        center = (self.grid_size - 1) / 2.0
        dist = torch.sqrt((yy.float() - center) ** 2 + (xx.float() - center) ** 2)
        bias = -dist / dist.max().clamp_min(1.0)
        self.register_buffer("center_bias", bias.reshape(1, self.grid_size * self.grid_size, 1), persistent=False)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        expected = self.grid_size * self.grid_size
        if tokens.size(1) != expected:
            pooled = tokens.mean(dim=1)
            weights = torch.full(
                (tokens.size(0), tokens.size(1), 1),
                1.0 / max(tokens.size(1), 1),
                device=tokens.device,
                dtype=tokens.dtype,
            )
            return self.proj(pooled), weights
        logits = self.content_score(tokens) + self.center_strength.clamp(0.0, 1.5) * self.center_bias.to(
            dtype=tokens.dtype,
            device=tokens.device,
        )
        weights = torch.softmax(logits, dim=1)
        pooled = (tokens * weights).sum(dim=1)
        return self.proj(pooled), weights
