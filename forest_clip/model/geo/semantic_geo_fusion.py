"""Independent 27-field Geo encoder and post-SemAlign semantic fusion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


GEO_GROUP_SLICES = ((0, 3), (3, 5), (5, 8), (8, 27))


@dataclass
class SemanticGeoFusionConfig:
    input_dim: int = 27
    semantic_dim: int = 512
    field_dim: int = 32
    hidden_dim: int = 192
    dropout: float = 0.10
    residual_scale_init: float = 0.20
    residual_scale_max: float = 0.65
    gate_floor: float = 0.02
    geo_mix_init: float = 0.30
    geo_mix_delta_max: float = 0.20
    # v3-only: logit-space biogeographic candidate prior and uncertainty routing.
    geo_prior_temperature: float = 0.10
    geo_prior_strength_init: float = 0.6
    geo_prior_strength_max: float = 2.0
    uncertainty_gate_hidden: int = 24
    acceptance_max: float = 0.42


class GeoFeatureNormalizer(nn.Module):
    """Apply train-split statistics while retaining an explicit missing mask."""

    def __init__(self, input_dim: int = 27) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(input_dim))
        self.register_buffer("std", torch.ones(input_dim))
        self.register_buffer("fitted", torch.tensor(False))

    @torch.no_grad()
    def fit(self, values: torch.Tensor, mask: torch.Tensor) -> None:
        values = values.to(device=self.mean.device, dtype=self.mean.dtype)
        mask = mask.to(device=self.mean.device, dtype=torch.bool)
        count = mask.sum(dim=0).clamp_min(1)
        mean = (values * mask).sum(dim=0) / count
        var = (((values - mean) * mask) ** 2).sum(dim=0) / count
        self.mean.copy_(mean)
        self.std.copy_(var.sqrt().clamp_min(1e-4))
        self.fitted.fill_(True)

    def forward(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if not bool(self.fitted):
            raise RuntimeError("GeoFeatureNormalizer must be fitted on the training split first.")
        mask = mask.to(dtype=torch.bool, device=values.device)
        normalized = (values - self.mean) / self.std
        return torch.where(mask, normalized.clamp(-6.0, 6.0), torch.zeros_like(normalized))


class IndependentGeoSemanticEncoder(nn.Module):
    """Encode masked coordinate/terrain/soil/climate groups into text space."""

    def __init__(self, config: Optional[SemanticGeoFusionConfig] = None) -> None:
        super().__init__()
        self.config = config or SemanticGeoFusionConfig()
        cfg = self.config
        self.normalizer = GeoFeatureNormalizer(cfg.input_dim)
        self.group_encoders = nn.ModuleList()
        for start, end in GEO_GROUP_SLICES:
            width = end - start
            self.group_encoders.append(nn.Sequential(
                nn.LayerNorm(width * 2),
                nn.Linear(width * 2, cfg.hidden_dim),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(cfg.hidden_dim, cfg.semantic_dim),
            ))
        self.group_queries = nn.Parameter(torch.zeros(len(GEO_GROUP_SLICES), cfg.semantic_dim))
        self.group_score = nn.Sequential(
            nn.LayerNorm(cfg.semantic_dim + 1),
            nn.Linear(cfg.semantic_dim + 1, 1),
        )
        self.output = nn.Sequential(
            nn.LayerNorm(cfg.semantic_dim),
            nn.Linear(cfg.semantic_dim, cfg.semantic_dim),
        )

    def forward(self, values: torch.Tensor, mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        normalized = self.normalizer(values.float(), mask)
        mask = mask.bool()
        tokens = []
        valid_ratios = []
        for encoder, (start, end) in zip(self.group_encoders, GEO_GROUP_SLICES):
            group_mask = mask[:, start:end]
            group = torch.cat([normalized[:, start:end], group_mask.float()], dim=-1)
            token = encoder(group)
            ratio = group_mask.float().mean(dim=-1, keepdim=True)
            tokens.append(token * ratio.gt(0).to(token.dtype))
            valid_ratios.append(ratio)
        token_tensor = torch.stack(tokens, dim=1)
        ratio_tensor = torch.stack(valid_ratios, dim=1)
        scores = self.group_score(torch.cat([token_tensor + self.group_queries, ratio_tensor], dim=-1)).squeeze(-1)
        valid_groups = ratio_tensor.squeeze(-1).gt(0)
        scores = scores.masked_fill(~valid_groups, -1e4)
        weights = torch.softmax(scores, dim=-1) * valid_groups.to(scores.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        pooled = (weights.unsqueeze(-1) * token_tensor).sum(dim=1)
        feature = F.normalize(self.output(pooled), dim=-1)
        return {
            "geo_feature": feature,
            "geo_group_tokens": token_tensor,
            "geo_group_weights": weights,
            "geo_valid_ratio": mask.float().mean(dim=-1),
        }


class VisualGeoSemanticResidualFusion(nn.Module):
    """Calibrate visual and Geo evidence after both enter the same text space."""

    def __init__(self, config: Optional[SemanticGeoFusionConfig] = None) -> None:
        super().__init__()
        self.config = config or SemanticGeoFusionConfig()
        cfg = self.config
        self.geo_encoder = IndependentGeoSemanticEncoder(cfg)
        self.geo_adapter = nn.Sequential(
            nn.LayerNorm(cfg.semantic_dim * 3),
            nn.Linear(cfg.semantic_dim * 3, cfg.hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, cfg.semantic_dim),
        )
        self.acceptance = nn.Sequential(
            nn.LayerNorm(8),
            nn.Linear(8, 24),
            nn.GELU(),
            nn.Linear(24, 1),
        )
        mix_init = min(max(cfg.geo_mix_init, 1e-4), 1.0 - 1e-4)
        self.geo_mix_logit = nn.Parameter(torch.logit(torch.tensor(mix_init)))
        ratio = cfg.residual_scale_init / max(cfg.residual_scale_max, 1e-6)
        self.residual_scale_logit = nn.Parameter(torch.logit(torch.tensor(ratio).clamp(1e-4, 1 - 1e-4)))
        nn.init.zeros_(self.geo_adapter[-1].weight)
        nn.init.zeros_(self.geo_adapter[-1].bias)

    @staticmethod
    def _retrieval_stats(feature: torch.Tensor, prototypes: torch.Tensor) -> torch.Tensor:
        scores = F.normalize(feature, dim=-1) @ F.normalize(prototypes, dim=-1).t()
        top2 = scores.topk(min(2, scores.size(-1)), dim=-1).values
        margin = top2[:, 0] - (top2[:, 1] if top2.size(-1) > 1 else 0.0)
        probs = F.softmax(scores * 10.0, dim=-1)
        entropy = -(probs * probs.clamp_min(1e-8).log()).sum(dim=-1)
        entropy = entropy / torch.log(torch.tensor(float(max(scores.size(-1), 2)), device=scores.device))
        return torch.stack([top2[:, 0], margin, entropy], dim=-1)

    def forward(
        self,
        visual_feature: torch.Tensor,
        geo_values: torch.Tensor,
        geo_mask: torch.Tensor,
        text_prototypes: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        visual = F.normalize(visual_feature.float(), dim=-1)
        geo_output = self.geo_encoder(geo_values, geo_mask)
        geo = geo_output["geo_feature"]
        projection = (geo * visual).sum(dim=-1, keepdim=True) * visual
        orthogonal = geo - projection
        adapted = torch.tanh(self.geo_adapter(torch.cat([visual, geo, orthogonal], dim=-1)))
        residual = F.normalize(orthogonal + adapted, dim=-1)

        visual_stats = self._retrieval_stats(visual, text_prototypes).detach()
        geo_stats = self._retrieval_stats(geo, text_prototypes).detach()
        agreement = (visual * geo).sum(dim=-1, keepdim=True).detach()
        evidence = torch.cat([visual_stats, geo_stats, agreement, geo_output["geo_valid_ratio"].unsqueeze(-1)], dim=-1)
        # A global validation-calibrated prior is the stable path. The sample
        # router can only make a bounded signed correction, so it cannot
        # collapse into the always-accept behavior of the previous sigmoid gate.
        global_mix = torch.sigmoid(self.geo_mix_logit)
        mix_delta = self.config.geo_mix_delta_max * torch.tanh(self.acceptance(evidence))
        acceptance = (global_mix + mix_delta).clamp(0.0, 1.0)
        valid_geo = geo_output["geo_valid_ratio"].gt(0).unsqueeze(-1).to(acceptance.dtype)
        acceptance = acceptance * valid_geo
        scale = torch.sigmoid(self.residual_scale_logit) * self.config.residual_scale_max
        posterior = (1.0 - acceptance) * visual + acceptance * geo
        interaction = acceptance * (1.0 - acceptance) * scale * residual
        fused = F.normalize(posterior + interaction, dim=-1)
        return {
            **geo_output,
            "visual_semantic_feature": visual,
            "geo_semantic_residual": residual,
            "geo_acceptance": acceptance,
            "geo_global_mix": global_mix,
            "geo_residual_scale": scale,
            "fused_semantic_feature": fused,
        }


class VisualGeoSemanticResidualFusionV3(VisualGeoSemanticResidualFusion):
    """Fuse visual and geographic semantic features with bounded uncertainty-aware routing and a biogeographic class prior.
    
    Inputs:
        visual_feature: Tensor with shape [B, 512].
        geo_values and geo_mask: Tensors with shape [B, 27].
        text_prototypes: Tensor with shape [C, 512].
    
    The output includes a fused semantic feature, geographic prior logits, prior strength, and geographic acceptance weights."""

    def __init__(self, config: Optional[SemanticGeoFusionConfig] = None) -> None:
        super().__init__(config)
        cfg = self.config
        # Use a wider feature-space router with dimensions 8 -> 32 -> 1.
        self.acceptance = nn.Sequential(
            nn.LayerNorm(8),
            nn.Linear(8, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.acceptance[-1].weight)
        nn.init.zeros_(self.acceptance[-1].bias)
        # Predict logit-prior strength from visual entropy, visual margin, Geo margin, and valid-data ratio.
        self.prior_strength_head = nn.Sequential(
            nn.LayerNorm(4),
            nn.Linear(4, cfg.uncertainty_gate_hidden),
            nn.GELU(),
            nn.Linear(cfg.uncertainty_gate_hidden, 1),
        )
        nn.init.zeros_(self.prior_strength_head[-1].weight)
        nn.init.zeros_(self.prior_strength_head[-1].bias)
        base = min(max(cfg.geo_prior_strength_init / max(cfg.geo_prior_strength_max, 1e-6), 1e-4), 1 - 1e-4)
        self.prior_strength_base_logit = nn.Parameter(torch.logit(torch.tensor(base)))

    def forward(
        self,
        visual_feature: torch.Tensor,
        geo_values: torch.Tensor,
        geo_mask: torch.Tensor,
        text_prototypes: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        cfg = self.config
        visual = F.normalize(visual_feature.float(), dim=-1)
        geo_output = self.geo_encoder(geo_values, geo_mask)
        geo = geo_output["geo_feature"]
        projection = (geo * visual).sum(dim=-1, keepdim=True) * visual
        orthogonal = geo - projection
        adapted = torch.tanh(self.geo_adapter(torch.cat([visual, geo, orthogonal], dim=-1)))
        residual = F.normalize(orthogonal + adapted, dim=-1)

        protos = F.normalize(text_prototypes.float(), dim=-1)
        geo_scores = geo @ protos.t()
        visual_stats = self._retrieval_stats(visual, protos).detach()
        geo_stats = self._retrieval_stats(geo, protos).detach()
        agreement = (visual * geo).sum(dim=-1, keepdim=True).detach()
        valid_ratio = geo_output["geo_valid_ratio"].unsqueeze(-1)
        valid_geo = valid_ratio.gt(0).to(visual.dtype)

        # ---- 1) Feature-space uncertainty routing with a bounded per-sample adjustment ----
        evidence = torch.cat([visual_stats, geo_stats, agreement, valid_ratio], dim=-1)
        base_mix = torch.sigmoid(self.geo_mix_logit)
        mix_delta = cfg.geo_mix_delta_max * torch.tanh(self.acceptance(evidence))
        acceptance = (base_mix + mix_delta).clamp(0.0, 1.0) * valid_geo
        scale = torch.sigmoid(self.residual_scale_logit) * cfg.residual_scale_max
        posterior = (1.0 - acceptance) * visual + acceptance * geo
        interaction = acceptance * (1.0 - acceptance) * scale * residual
        fused = F.normalize(posterior + interaction, dim=-1)

        # ---- 2) Logit-space biogeographic candidate prior log P(species|geo) ----
        geo_prior_logit = F.log_softmax(geo_scores / max(cfg.geo_prior_temperature, 1e-4), dim=-1)
        geo_prior_logit = geo_prior_logit - geo_prior_logit.mean(dim=-1, keepdim=True)
        visual_entropy = visual_stats[:, 2:3]
        visual_uncertain = 1.0 - visual_stats[:, 1:2]
        geo_margin = geo_stats[:, 1:2]
        strength_feat = torch.cat([visual_entropy, visual_uncertain, geo_margin, valid_ratio], dim=-1)
        strength_logit = self.prior_strength_head(strength_feat) + self.prior_strength_base_logit
        prior_strength = cfg.geo_prior_strength_max * torch.sigmoid(strength_logit) * valid_geo

        return {
            **geo_output,
            "visual_semantic_feature": visual,
            "geo_semantic_residual": residual,
            "geo_acceptance": acceptance,
            "geo_global_mix": base_mix,
            "geo_residual_scale": scale,
            "geo_prior_logit": geo_prior_logit,
            "geo_prior_strength": prior_strength,
            "fused_semantic_feature": fused,
        }


class ConflictAwareVisualGeoFusion(VisualGeoSemanticResidualFusion):
    """Fusion-only Geo head with conflict-aware routing in the frozen text space.

    The module always returns one normalized 512D fused semantic feature. Geo is
    encoded independently and enters only after visual-text alignment. Prototype
    logits are used as routing evidence, but no class-logit prior is appended to
    the final prediction; this keeps the feature consumed by Forest-LLaVA equal
    to the feature evaluated by retrieval.
    """

    def __init__(self, config: Optional[SemanticGeoFusionConfig] = None) -> None:
        super().__init__(config)
        cfg = self.config
        # visual/Geo retrieval stats, cosine agreement, valid ratio, top-1
        # agreement, Jensen-Shannon disagreement, and top-5 overlap.
        self.acceptance = nn.Sequential(
            nn.LayerNorm(11),
            nn.Linear(11, 48),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(48, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )
        nn.init.zeros_(self.acceptance[-1].weight)
        nn.init.zeros_(self.acceptance[-1].bias)

    @staticmethod
    def _distribution_conflict(
        visual_scores: torch.Tensor,
        geo_scores: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        visual_prob = F.softmax(visual_scores * 10.0, dim=-1)
        geo_prob = F.softmax(geo_scores * 10.0, dim=-1)
        mixture = 0.5 * (visual_prob + geo_prob)
        js = 0.5 * (
            (visual_prob * (visual_prob.clamp_min(1e-8).log() - mixture.clamp_min(1e-8).log())).sum(-1)
            + (geo_prob * (geo_prob.clamp_min(1e-8).log() - mixture.clamp_min(1e-8).log())).sum(-1)
        )
        visual_top5 = visual_scores.topk(min(5, visual_scores.size(-1)), dim=-1).indices
        geo_top5 = geo_scores.topk(min(5, geo_scores.size(-1)), dim=-1).indices
        overlap = visual_top5.unsqueeze(-1).eq(geo_top5.unsqueeze(-2)).any(-1).float().mean(-1)
        top1_agreement = visual_scores.argmax(-1).eq(geo_scores.argmax(-1)).float()
        return top1_agreement.unsqueeze(-1), js.unsqueeze(-1), overlap.unsqueeze(-1)

    def forward(
        self,
        visual_feature: torch.Tensor,
        geo_values: torch.Tensor,
        geo_mask: torch.Tensor,
        text_prototypes: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        cfg = self.config
        visual = F.normalize(visual_feature.float(), dim=-1)
        geo_output = self.geo_encoder(geo_values, geo_mask)
        geo = geo_output["geo_feature"]
        protos = F.normalize(text_prototypes.float(), dim=-1)
        visual_scores = visual @ protos.t()
        geo_scores = geo @ protos.t()

        projection = (geo * visual).sum(dim=-1, keepdim=True) * visual
        orthogonal = geo - projection
        adapted = torch.tanh(self.geo_adapter(torch.cat([visual, geo, orthogonal], dim=-1)))
        residual = F.normalize(orthogonal + adapted, dim=-1)

        visual_stats = self._retrieval_stats(visual, protos).detach()
        geo_stats = self._retrieval_stats(geo, protos).detach()
        agreement = (visual * geo).sum(dim=-1, keepdim=True).detach()
        valid_ratio = geo_output["geo_valid_ratio"].unsqueeze(-1)
        valid_geo = valid_ratio.gt(0).to(visual.dtype)
        top1_agreement, js_conflict, top5_overlap = self._distribution_conflict(
            visual_scores.detach(), geo_scores.detach()
        )
        evidence = torch.cat([
            visual_stats, geo_stats, agreement, valid_ratio,
            top1_agreement, js_conflict, top5_overlap,
        ], dim=-1)

        base_mix = torch.sigmoid(self.geo_mix_logit)
        mix_delta = cfg.geo_mix_delta_max * torch.tanh(self.acceptance(evidence))
        acceptance = (base_mix + mix_delta).clamp(0.0, 1.0) * valid_geo
        scale = torch.sigmoid(self.residual_scale_logit) * cfg.residual_scale_max

        # Keep the visual coefficient fixed at one. The router can suppress
        # harmful Geo without attenuating the frozen visual semantic anchor.
        fused = F.normalize(visual + acceptance * geo + scale * acceptance * residual, dim=-1)
        return {
            **geo_output,
            "visual_semantic_feature": visual,
            "geo_semantic_residual": residual,
            "geo_acceptance": acceptance,
            "geo_global_mix": base_mix,
            "geo_residual_scale": scale,
            "visual_geo_top1_agreement": top1_agreement,
            "visual_geo_js_conflict": js_conflict,
            "visual_geo_top5_overlap": top5_overlap,
            "fused_semantic_feature": fused,
        }


class VisualProtectedGeoEvidenceFusion(nn.Module):
    """Inject a bounded Geo prototype residual while preserving visual evidence.

    The visual and Geo branches stay in the frozen GGT text space. Their
    prototype distributions define a semantic correction direction, while a
    small evidence router predicts only its magnitude. The returned 512D
    feature is therefore the same representation used for retrieval and later
    consumed by the LLM.
    """

    def __init__(self, config: Optional[SemanticGeoFusionConfig] = None) -> None:
        super().__init__()
        self.config = config or SemanticGeoFusionConfig()
        cfg = self.config
        self.geo_encoder = IndependentGeoSemanticEncoder(cfg)
        self.acceptance = nn.Sequential(
            nn.LayerNorm(8),
            nn.Linear(8, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )
        nn.init.zeros_(self.acceptance[-1].weight)
        nn.init.zeros_(self.acceptance[-1].bias)
        # The three Geo-only warm-up epochs run before this correction is used.
        # Joint training then starts conservatively without reducing the visual
        # coefficient, while retaining enough gradient to learn useful rescue.
        mix_init = max(float(cfg.geo_mix_init), 1e-4)
        self.geo_mix_raw = nn.Parameter(torch.log(torch.expm1(torch.tensor(mix_init))))

    def forward(
        self,
        visual_feature: torch.Tensor,
        geo_values: torch.Tensor,
        geo_mask: torch.Tensor,
        text_prototypes: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        cfg = self.config
        visual = F.normalize(visual_feature.float(), dim=-1)
        geo_output = self.geo_encoder(geo_values, geo_mask)
        geo = geo_output["geo_feature"]
        prototypes = F.normalize(text_prototypes.float(), dim=-1)
        visual_scores = visual @ prototypes.t()
        geo_scores = geo @ prototypes.t()

        visual_stats = VisualGeoSemanticResidualFusion._retrieval_stats(visual, prototypes).detach()
        geo_stats = VisualGeoSemanticResidualFusion._retrieval_stats(geo, prototypes).detach()
        agreement = (visual * geo).sum(dim=-1, keepdim=True).detach()
        valid_ratio = geo_output["geo_valid_ratio"].unsqueeze(-1)
        evidence = torch.cat([visual_stats, geo_stats, agreement, valid_ratio], dim=-1)

        base_mix = F.softplus(self.geo_mix_raw)
        evidence_scale = 2.0 * torch.sigmoid(self.acceptance(evidence))
        acceptance = (base_mix * evidence_scale).clamp(0.0, cfg.acceptance_max)
        acceptance = acceptance * valid_ratio.gt(0).to(acceptance.dtype)

        # Prototype-distribution differences retain only the class evidence
        # supplied by Geo. Removing the visual-parallel component makes a small
        # correction effective without attenuating the visual anchor.
        evidence_temperature = max(cfg.geo_prior_temperature, 1e-4)
        visual_prob = F.softmax(visual_scores / evidence_temperature, dim=-1)
        geo_prob = F.softmax(geo_scores / evidence_temperature, dim=-1)
        semantic_residual = (geo_prob - visual_prob) @ prototypes
        semantic_residual = semantic_residual - (
            semantic_residual * visual
        ).sum(dim=-1, keepdim=True) * visual
        residual_norm = semantic_residual.norm(dim=-1, keepdim=True)
        semantic_residual = semantic_residual / residual_norm.clamp_min(1e-6)
        semantic_residual = semantic_residual * residual_norm.gt(1e-6).to(semantic_residual.dtype)
        fused = F.normalize(visual + acceptance * semantic_residual, dim=-1)

        return {
            **geo_output,
            "visual_semantic_feature": visual,
            "geo_semantic_residual": semantic_residual,
            "geo_acceptance": acceptance,
            "geo_acceptance_probability": acceptance / max(cfg.acceptance_max, 1e-6),
            "geo_global_mix": base_mix,
            "fused_semantic_feature": fused,
        }


class VisualGeoClassLogitExpertFusion(VisualGeoSemanticResidualFusion):
    """Shared v1 feature fusion plus a bounded class-conditional Geo expert.

    The v1 512D fused feature remains the semantic output consumed by the LLM.
    The expert only calibrates prototype logits for Top-K decision making.
    """

    def __init__(self, config: Optional[SemanticGeoFusionConfig] = None) -> None:
        super().__init__(config)
        cfg = self.config
        self.expert_router = nn.Sequential(
            nn.LayerNorm(8),
            nn.Linear(8, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )
        nn.init.zeros_(self.expert_router[-1].weight)
        nn.init.zeros_(self.expert_router[-1].bias)
        self.class_geo_scale_logit = nn.Parameter(torch.zeros(50))
        self.expert_strength_raw = nn.Parameter(torch.tensor(-2.0))

    def forward(
        self,
        visual_feature: torch.Tensor,
        geo_values: torch.Tensor,
        geo_mask: torch.Tensor,
        text_prototypes: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        output = super().forward(visual_feature, geo_values, geo_mask, text_prototypes)
        visual = output["visual_semantic_feature"]
        geo = output["geo_feature"]
        prototypes = F.normalize(text_prototypes.float(), dim=-1)
        visual_scores = visual @ prototypes.t()
        geo_scores = geo @ prototypes.t()
        visual_stats = self._retrieval_stats(visual, prototypes).detach()
        geo_stats = self._retrieval_stats(geo, prototypes).detach()
        agreement = (visual * geo).sum(dim=-1, keepdim=True).detach()
        valid_ratio = output["geo_valid_ratio"].unsqueeze(-1)
        evidence = torch.cat([visual_stats, geo_stats, agreement, valid_ratio], dim=-1)

        sample_gate = torch.sigmoid(self.expert_router(evidence))
        sample_gate = sample_gate * valid_ratio.gt(0).to(sample_gate.dtype)
        class_gate = torch.sigmoid(self.class_geo_scale_logit).unsqueeze(0)
        strength = 0.50 * torch.sigmoid(self.expert_strength_raw)
        # Center each source so the correction only changes class ranking.
        geo_centered = geo_scores - geo_scores.mean(dim=-1, keepdim=True)
        visual_centered = visual_scores - visual_scores.mean(dim=-1, keepdim=True)
        geo_novelty = geo_centered - 0.25 * visual_centered
        correction = strength * sample_gate * class_gate * geo_novelty
        output.update({
            "decision_logit_correction": correction,
            "expert_sample_gate": sample_gate,
            "expert_class_gate": class_gate,
            "expert_strength": strength,
        })
        return output


__all__ = [
    "GeoFeatureNormalizer",
    "IndependentGeoSemanticEncoder",
    "SemanticGeoFusionConfig",
    "VisualGeoSemanticResidualFusion",
    "VisualGeoSemanticResidualFusionV3",
    "ConflictAwareVisualGeoFusion",
    "VisualProtectedGeoEvidenceFusion",
    "VisualGeoClassLogitExpertFusion",
]
