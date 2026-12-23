"""ForestCLIP V16 score/evidence fusion modules.

V16 deliberately keeps the formal single-modal SemCLIP retrieval paths outside
the model.  The model receives already computed O/MSI/SAR retrieval logits and
only learns score-level evidence routing.  This avoids the V10-V15 failure mode
where frozen aligned embeddings were rewritten by randomly initialized
feature-fusion blocks.
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from forest_clip.model.fusion.shared_fusion import (
    MODALITIES,
    masked_weighted_native_logits,
    native_logit_reliability_features,
    native_topk_candidate_support,
    native_topk_overlap_features,
    normalize_modality_mask,
    normalized_prior_weights,
    sanitize_native_logits,
    stack_native_logits,
)


def _as_logit_dict(native_logits: Mapping[str, torch.Tensor] | torch.Tensor) -> Dict[str, torch.Tensor]:
    """Return O/MSI/SAR logits as a modality dict.

    Args:
        native_logits: either ``{"optical": [B,C], ...}`` or ``[B,3,C]``.
    """
    if isinstance(native_logits, torch.Tensor):
        if native_logits.dim() != 3 or native_logits.size(1) != len(MODALITIES):
            raise ValueError(f"native logits tensor must be [B,3,C], got {tuple(native_logits.shape)}")
        return {
            mod: sanitize_native_logits(native_logits[:, idx])
            for idx, mod in enumerate(MODALITIES)
        }
    return {mod: sanitize_native_logits(native_logits[mod]) for mod in MODALITIES}


class FixedWeightedLogitV16(nn.Module):
    """V16 WeightedLogit: exact DirectSemCLIP weighted-logit baseline.

    This is intentionally non-trainable.  It is the strongest clean score-level
    late-fusion baseline: formal O/M/S SemCLIP logits plus masked normalized
    fixed weights.
    Single-modality metrics should be reported directly from the native logits,
    not through this module.
    """

    official_name = "WeightedLogit-DirectSemCLIP-V16"

    def __init__(self, prior_weights: Tuple[float, float, float] = (1.0, 0.45, 0.05)) -> None:
        super().__init__()
        self.register_buffer("prior_weights", torch.tensor(prior_weights, dtype=torch.float32))

    def forward(
        self,
        native_logits: Mapping[str, torch.Tensor] | torch.Tensor,
        modality_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        logits = _as_logit_dict(native_logits)
        first = logits["optical"]
        bsz = first.size(0)
        prior_logits = self.prior_weights.to(device=first.device, dtype=first.dtype).clamp_min(1e-6).log()
        prior_logits = prior_logits.view(1, -1).expand(bsz, -1)
        scores, weights = masked_weighted_native_logits(logits, prior_logits, modality_mask=modality_mask)
        return {
            "scores": sanitize_native_logits(scores),
            "weights": weights,
            "completed_logits": stack_native_logits(logits),
            "pseudo_mask": torch.zeros(bsz, len(MODALITIES), device=first.device, dtype=first.dtype),
        }

    def prior_loss(self, weights: torch.Tensor, modality_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        target = normalized_prior_weights(
            self.prior_weights,
            modality_mask,
            weights.size(0),
            weights.device,
            weights.dtype,
        )
        return F.mse_loss(weights, target)


class ScoreEvidenceRouterV16(nn.Module):
    """Alignment-preserving score/evidence router with optional missing completion.

    The model never rewrites SemCLIP image embeddings.  It only uses:
      - formal single-modal retrieval logits;
      - reliability statistics from those logits;
      - unlabeled Top-K candidate support;
      - optional pseudo logits for missing modalities, generated from available
        modality logits with a class-shared source mixer.

    This keeps full-modality fusion close to DirectSemCLIP weighted logits while
    giving the model a meaningful place to improve missing-modality and conflict
    cases.
    """

    official_name = "ForestCLIP-EvidenceMoE-V16"

    def __init__(
        self,
        num_classes: int,
        prior_weights: Tuple[float, float, float] = (1.0, 0.45, 0.05),
        router_hidden: int = 96,
        router_residual_init: float = -2.4,
        candidate_support_topk: int = 5,
        candidate_support_scale: float = 0.025,
        enable_completion: bool = True,
        pseudo_weight_bias_init: float = -1.15,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.candidate_support_topk = int(candidate_support_topk)
        self.enable_completion = bool(enable_completion)
        self.register_buffer("prior_weights", torch.tensor(prior_weights, dtype=torch.float32))

        # 18 reliability + 6 topK overlap + 4 support stats + 3 pseudo indicators.
        router_in = 31
        self.router = nn.Sequential(
            nn.LayerNorm(router_in),
            nn.Linear(router_in, int(router_hidden)),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(int(router_hidden), len(MODALITIES)),
        )
        self.router_residual_scale = nn.Parameter(torch.tensor(float(router_residual_init)))
        self.candidate_support_scale = nn.Parameter(torch.tensor(float(candidate_support_scale)))

        # Row = target missing modality, column = available source modality.
        # Initialization follows the validated O > MSI > SAR evidence prior.
        source_prior = torch.tensor(prior_weights, dtype=torch.float32).clamp_min(1e-6).log()
        self.completion_source_logits = nn.Parameter(source_prior.view(1, -1).repeat(len(MODALITIES), 1))
        self.pseudo_logit_scale = nn.Parameter(torch.full((len(MODALITIES),), torch.logit(torch.tensor(0.82))))
        self.pseudo_weight_bias = nn.Parameter(torch.full((len(MODALITIES),), float(pseudo_weight_bias_init)))

    def _complete_logits(
        self,
        logits: Dict[str, torch.Tensor],
        modality_mask: Optional[torch.Tensor],
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        first = logits["optical"]
        bsz = first.size(0)
        mask = normalize_modality_mask(modality_mask, bsz, first.device, first.dtype)
        if not self.enable_completion:
            return logits, torch.zeros_like(mask)

        stacked = stack_native_logits(logits)
        completed = stacked.clone()
        pseudo_mask = (1.0 - mask).clamp(0.0, 1.0)
        for target_idx in range(len(MODALITIES)):
            missing = mask[:, target_idx] <= 0
            if not missing.any():
                continue
            src_logits = self.completion_source_logits[target_idx].to(device=first.device, dtype=first.dtype)
            src_logits = src_logits.view(1, -1).expand(bsz, -1)
            src_weights = F.softmax(src_logits.masked_fill(mask <= 0, -1e4), dim=-1)
            src_weights = src_weights * mask
            src_weights = src_weights / src_weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
            pseudo = (stacked * src_weights.unsqueeze(-1)).sum(dim=1)
            scale = torch.sigmoid(self.pseudo_logit_scale[target_idx]).to(device=first.device, dtype=first.dtype)
            completed[missing, target_idx] = pseudo[missing] * scale
        return {
            mod: sanitize_native_logits(completed[:, idx])
            for idx, mod in enumerate(MODALITIES)
        }, pseudo_mask

    def _router_features(
        self,
        logits: Dict[str, torch.Tensor],
        modality_mask: Optional[torch.Tensor],
        pseudo_mask: torch.Tensor,
    ) -> torch.Tensor:
        first = logits["optical"]
        bsz = first.size(0)
        weight_mask = (
            torch.ones_like(pseudo_mask)
            if self.enable_completion
            else normalize_modality_mask(modality_mask, bsz, first.device, first.dtype)
        )
        reliability = native_logit_reliability_features(logits, modality_mask=weight_mask)
        overlap = native_topk_overlap_features(
            logits, modality_mask=weight_mask, topk=max(1, self.candidate_support_topk),
        )
        support = native_topk_candidate_support(
            logits, modality_mask=weight_mask, topk=max(1, self.candidate_support_topk),
        )
        support_stats = torch.stack(
            [
                support.mean(dim=-1),
                support.max(dim=-1).values,
                support.std(dim=-1),
                weight_mask.sum(dim=-1) / float(len(MODALITIES)),
            ],
            dim=-1,
        )
        features = torch.cat([reliability, overlap, support_stats, pseudo_mask], dim=-1)
        return torch.nan_to_num(features.float(), nan=0.0, posinf=10.0, neginf=-10.0).clamp(-10.0, 10.0)

    def forward(
        self,
        native_logits: Mapping[str, torch.Tensor] | torch.Tensor,
        modality_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        raw_logits = _as_logit_dict(native_logits)
        first = raw_logits["optical"]
        bsz = first.size(0)
        mask = normalize_modality_mask(modality_mask, bsz, first.device, first.dtype)
        logits, pseudo_mask = self._complete_logits(raw_logits, mask)
        features = self._router_features(logits, mask, pseudo_mask).to(device=first.device, dtype=first.dtype)

        prior_logits = self.prior_weights.to(device=first.device, dtype=first.dtype).clamp_min(1e-6).log()
        prior_logits = prior_logits.view(1, -1).expand(bsz, -1)
        delta = torch.tanh(self.router(features))
        scale = torch.sigmoid(self.router_residual_scale.clamp(-8.0, 2.0)).to(dtype=first.dtype)
        weight_logits = prior_logits + scale * delta
        if self.enable_completion:
            weight_logits = weight_logits + pseudo_mask * self.pseudo_weight_bias.to(
                device=first.device, dtype=first.dtype,
            ).view(1, -1)
            weight_mask = torch.ones_like(mask)
        else:
            weight_mask = mask

        scores, weights = masked_weighted_native_logits(logits, weight_logits, modality_mask=weight_mask)
        support = native_topk_candidate_support(
            logits,
            modality_mask=weight_mask,
            topk=max(1, self.candidate_support_topk),
        ).to(device=first.device, dtype=first.dtype)
        support_scale = self.candidate_support_scale.to(device=first.device, dtype=first.dtype).clamp(0.0, 0.10)
        support_boost = support_scale * (support - support.mean(dim=1, keepdim=True))
        scores = sanitize_native_logits(scores + support_boost)
        return {
            "scores": scores,
            "weights": weights,
            "features": features,
            "completed_logits": stack_native_logits(logits),
            "pseudo_mask": pseudo_mask,
            "candidate_support": support,
            "candidate_support_scale": support_scale.detach(),
            "router_residual_scale": scale.detach(),
        }

    def prior_loss(self, weights: torch.Tensor, modality_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Completion can activate pseudo modalities, but the target still starts
        # from the validated prior with unavailable branches softly discouraged.
        target = normalized_prior_weights(
            self.prior_weights,
            modality_mask,
            weights.size(0),
            weights.device,
            weights.dtype,
        )
        if self.enable_completion:
            mask = normalize_modality_mask(modality_mask, weights.size(0), weights.device, weights.dtype)
            target = target * mask + 0.08 * (1.0 - mask)
            target = target / target.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return F.mse_loss(weights, target)


WeightedLogitV16 = FixedWeightedLogitV16
EvidenceMoEV16 = ScoreEvidenceRouterV16


__all__ = [
    "EvidenceMoEV16",
    "FixedWeightedLogitV16",
    "WeightedLogitV16",
    "ScoreEvidenceRouterV16",
]
