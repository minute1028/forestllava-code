"""Shared modality names and score-level reliability helpers."""

from __future__ import annotations

from typing import Mapping, Optional

import torch
import torch.nn.functional as F


MODALITIES = ("optical", "msi", "sar")


def score_prior_from_logits(
    logits_by_modality: Mapping[str, torch.Tensor],
    modality_mask: Optional[torch.Tensor] = None,
    temperature: float = 0.35,
    eps: float = 1e-6,
) -> Optional[torch.Tensor]:
    """Map O/M/S class logits to a reliability prior of shape ``[B, 3]``."""
    parts = []
    ref: Optional[torch.Tensor] = None
    for modality in MODALITIES:
        logits = logits_by_modality.get(modality)
        if not isinstance(logits, torch.Tensor):
            return None
        logits = logits.float()
        ref = logits
        probabilities = F.softmax(logits, dim=-1)
        topk = probabilities.topk(min(2, probabilities.size(-1)), dim=-1).values
        confidence = topk[:, 0]
        margin = topk[:, 0] - (topk[:, 1] if topk.size(1) > 1 else 0.0)
        entropy = -(probabilities * probabilities.clamp_min(eps).log()).sum(dim=-1)
        entropy = entropy / max(float(torch.log(torch.tensor(
            probabilities.size(-1), dtype=probabilities.dtype
        )).item()), eps)
        raw = 1.05 * confidence + 0.85 * margin + 0.55 * (1.0 - entropy)
        parts.append(raw)
    if ref is None:
        return None
    prior_logits = torch.stack(parts, dim=-1)
    if modality_mask is None:
        mask = torch.ones_like(prior_logits)
    else:
        mask = modality_mask.float().to(
            device=prior_logits.device, dtype=prior_logits.dtype
        ).clamp(0.0, 1.0)
    prior_logits = prior_logits.masked_fill(mask <= 0.0, -1e4)
    prior = F.softmax(prior_logits / max(float(temperature), eps), dim=-1)
    prior = prior * mask
    denominator = prior.sum(dim=-1, keepdim=True)
    fallback = mask / mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
    return torch.where(
        denominator > eps, prior / denominator.clamp_min(eps), fallback
    )
