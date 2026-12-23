"""Stable utility blocks used by the finalized VisualFusion-v9D route."""

from __future__ import annotations

import torch
import torch.nn as nn


def finite(x: torch.Tensor, clamp: float = 8.0) -> torch.Tensor:
    return torch.nan_to_num(x, nan=0.0, posinf=clamp, neginf=-clamp).clamp(-clamp, clamp)


def logit_from_ratio(value: float, max_value: float) -> torch.Tensor:
    ratio = torch.tensor(float(value) / max(float(max_value), 1e-6), dtype=torch.float32)
    return torch.logit(ratio.clamp(1e-4, 1.0 - 1e-4))


class EvidenceGroupRouter(nn.Module):
    """Route each feature group to MSI, SAR, shared, or an implicit null path."""

    def __init__(self, groups: int, dropout: float, mode: str = "decoupled") -> None:
        super().__init__()
        if mode not in {"decoupled", "coupled_null"}:
            raise ValueError(f"Unsupported evidence router mode: {mode}")
        self.groups = int(groups)
        self.mode = mode
        self.net = nn.Sequential(
            nn.LayerNorm(17),
            nn.Linear(17, 48),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(48, self.groups * 4),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, evidence: torch.Tensor, allowed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.net(evidence).view(evidence.size(0), 4, self.groups)
        branch_logits, strength_logits = logits[:, :3], logits[:, 3]
        branch_logits = branch_logits.masked_fill(~allowed.bool().unsqueeze(-1), -1e4)
        active = allowed.any(dim=1, keepdim=True).unsqueeze(-1)
        if self.mode == "coupled_null":
            coupled = torch.cat([branch_logits, strength_logits.unsqueeze(1)], dim=1)
            routes = torch.softmax(coupled, dim=1)[:, :3]
            strength = active.squeeze(1).to(routes.dtype).expand(-1, self.groups)
        else:
            strength_logits = logits[:, 3]
            routes = torch.softmax(branch_logits, dim=1)
            strength = torch.sigmoid(strength_logits) * active.squeeze(1).to(strength_logits.dtype)
        routes = routes * active.to(routes.dtype)
        return routes, strength

    def expand(self, gates: torch.Tensor, dim: int) -> torch.Tensor:
        width = (dim + self.groups - 1) // self.groups
        return gates.repeat_interleave(width, dim=-1)[..., :dim]


__all__ = ["EvidenceGroupRouter", "finite", "logit_from_ratio"]
