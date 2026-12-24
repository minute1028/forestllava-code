"""Lightweight token, pooling, and pairwise interaction blocks for fusion."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from forestllava.stage3_semalign_geo.semalign.single_modal import ProjectionHead


def _finite(x: torch.Tensor, clamp: float = 8.0) -> torch.Tensor:
    return torch.nan_to_num(x, nan=0.0, posinf=clamp, neginf=-clamp).clamp(-clamp, clamp)


class ModalityTokenProjector(nn.Module):
    """Project heterogeneous modality tokens/global features into common_dim.

    Args:
        tokens: [B, N, D_token_native]
        global_feat: [B, D_global_native]

    Returns:
        proj_tokens: [B, N, common_dim]
        proj_global: [B, common_dim]
    """

    def __init__(
        self,
        native_dim: int,
        common_dim: int = 512,
        token_budget: int = 16,
        dropout: float = 0.08,
        token_native_dim: Optional[int] = None,
    ):
        super().__init__()
        self.common_dim = int(common_dim)
        self.token_budget = int(token_budget)
        self._token_native_dim = int(token_native_dim if token_native_dim is not None else native_dim)
        self._global_native_dim = int(native_dim)

        self.proj = nn.Sequential(
            nn.LayerNorm(self._token_native_dim),
            nn.Linear(self._token_native_dim, common_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(common_dim, common_dim),
            nn.LayerNorm(common_dim),
        )
        self.global_proj = ProjectionHead(self._global_native_dim, common_dim, dropout=dropout)

    def forward(self, tokens: torch.Tensor, global_feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        proj_tokens = self.proj(tokens)
        proj_global = self.global_proj(global_feat)
        return proj_tokens, proj_global


class AttentionPool(nn.Module):
    """Learned-query attention pooling over tokens. Output shape: [B, D]."""

    def __init__(self, dim: int = 512, dropout: float = 0.08):
        super().__init__()
        self.query = nn.Parameter(torch.randn(dim) * 0.02)
        self.ln = nn.LayerNorm(dim)
        self.scale = dim ** -0.5
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.ln(tokens)
        attn = torch.matmul(x, self.query) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        return torch.matmul(attn.unsqueeze(1), x).squeeze(1)


class PairwiseInteractionTokens(nn.Module):
    """Construct explicit OM/OS/MS interaction tokens from global features."""

    def __init__(self, dim: int = 512, dropout: float = 0.08):
        super().__init__()
        self.om = self._make_pair(dim, dropout)
        self.os = self._make_pair(dim, dropout)
        self.ms = self._make_pair(dim, dropout)

    @staticmethod
    def _make_pair(dim: int, dropout: float) -> nn.Sequential:
        return nn.Sequential(
            nn.LayerNorm(dim * 4),
            nn.Linear(dim * 4, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
        )

    def _pair(self, a: torch.Tensor, b: torch.Tensor, proj: nn.Module) -> torch.Tensor:
        return proj(torch.cat([a, b, torch.abs(a - b), a * b], dim=-1))

    def forward(
        self,
        o_global: torch.Tensor,
        m_global: torch.Tensor,
        s_global: torch.Tensor,
        modality_mask: torch.Tensor,
    ) -> torch.Tensor:
        mask = modality_mask.float().to(device=o_global.device, dtype=o_global.dtype).clamp(0.0, 1.0)
        om = self._pair(o_global, m_global, self.om) * (mask[:, 0:1] * mask[:, 1:2])
        os = self._pair(o_global, s_global, self.os) * (mask[:, 0:1] * mask[:, 2:3])
        ms = self._pair(m_global, s_global, self.ms) * (mask[:, 1:2] * mask[:, 2:3])
        return torch.stack([om, os, ms], dim=1)


__all__ = [
    "AttentionPool",
    "ModalityTokenProjector",
    "PairwiseInteractionTokens",
    "_finite",
]
