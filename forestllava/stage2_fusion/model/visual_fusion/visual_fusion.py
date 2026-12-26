"""VisualFusion-v9D: discriminative-carrier complementary feature fusion."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Dict, Mapping, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from forestllava.stage2_fusion.model.visual_fusion.common import (
    EvidenceGroupRouter,
    finite,
    logit_from_ratio,
)


@dataclass
class VisualFusionConfig:
    output_dim: int = 768
    fusion_dim: int = 768
    dropout: float = 0.10
    native_dim_optical: int = 768
    native_dim_msi: int = 512
    native_dim_sar: int = 1280
    token_budget_optical: int = 64
    token_budget_msi: int = 72
    token_budget_sar: int = 24
    groups: int = 8
    bottleneck: int = 128
    fine_bottleneck: int = 96
    weak_fine_init: float = 0.35
    residual_budget_init: float = 0.14
    residual_budget_max: float = 0.38
    uncertain_budget_boost: float = 0.30
    evidence_temperature: float = 0.08
    router_mode: str = "coupled_null"
    use_shared_complement: bool = True
    # Single-MSI complement representation: [msi, sar, |msi-sar|] instead of [carrier, msi, sar, |msi-sar|].
    single_msi_shared_complement: bool = False
    # True uses the current optical context carrier; False uses the optical coarse carrier for checkpoint compatibility.
    use_context_carrier: bool = True
    sar_acceptance_floor: float = 0.10
    sar_acceptance_init: float = 0.80
    use_sar_acceptance: bool = True
    use_dual_scale_detail: bool = True
    use_evidence_router: bool = True
    use_optical_carrier_residual: bool = True
    use_missing_adapter: bool = False
    missing_adapter_scale_max: float = 0.20
    # False is for reproducing historical checkpoints' evaluation protocol only.
    strict_missing_evidence: bool = True
    equal_nonnull: bool = False
    random_group_seed: Optional[int] = None


def local_tokens(feat, budget):
    """Select evenly spaced tokens from [B, T, D], falling back to the global feature when no tokens are available."""
    tokens = feat.get("tokens")
    if not isinstance(tokens, torch.Tensor):
        tokens = feat["global_feature"].unsqueeze(1)
    if 0 < budget < tokens.size(1):
        idx = torch.linspace(0, tokens.size(1)-1, budget, device=tokens.device).round().long()
        tokens = tokens.index_select(1, idx)
    return tokens


class CarrierScaleAdapter(nn.Module):
    """Build a dual-scale optical representation from bounded token detail."""

    def __init__(self, dim: int, bottleneck: int, token_budget: int, dropout: float) -> None:
        super().__init__()
        self.token_budget = int(token_budget)
        self.register_buffer("local_reference", None)
        self.detail = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Linear(dim * 2, bottleneck),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck, dim),
        )

    def forward(self, feat: Mapping[str, torch.Tensor], present: torch.Tensor) -> Dict[str, torch.Tensor]:
        coarse = feat["global_feature"]
        if self.local_reference is None:
            fine = local_tokens(feat, self.token_budget).mean(dim=1)
        else:
            fine = self.local_reference.to(coarse).expand_as(coarse)
        detail = torch.tanh(self.detail(torch.cat([coarse, fine], dim=-1)))
        keep = present.to(coarse.dtype).unsqueeze(-1)
        return {"coarse": coarse * keep, "context": (coarse + 0.15 * detail) * keep, "detail": detail * keep}


class WeakDualScaleAdapter(nn.Module):
    """Map weak-modality global and local evidence into the carrier space."""

    def __init__(
        self,
        native_dim: int,
        carrier_dim: int,
        bottleneck: int,
        token_budget: int,
        fine_init: float,
        dropout: float,
    ) -> None:
        super().__init__()
        self.token_budget = int(token_budget)
        self.register_buffer("local_reference", None)
        self.project = nn.Sequential(nn.LayerNorm(native_dim), nn.Linear(native_dim, carrier_dim))
        self.detail = nn.Sequential(
            nn.LayerNorm(carrier_dim * 2),
            nn.Linear(carrier_dim * 2, bottleneck),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck, carrier_dim),
        )
        self.fine_mix_logit = nn.Parameter(
            torch.logit(torch.tensor(float(fine_init)).clamp(1e-4, 1.0 - 1e-4))
        )

    def forward(self, feat: Mapping[str, torch.Tensor], present: torch.Tensor) -> Dict[str, torch.Tensor]:
        coarse = self.project(feat["global_feature"])
        if self.local_reference is None:
            fine = self.project(local_tokens(feat, self.token_budget)).mean(dim=1)
        else:
            # Training references use per-token normalization without affine parameters; the affine transform and projection remain trainable.
            norm, linear = self.project
            ref = self.local_reference * norm.weight + norm.bias
            fine = linear(ref.unsqueeze(0)).expand_as(coarse)
        detail = torch.tanh(self.detail(torch.cat([coarse, fine - coarse], dim=-1)))
        ratio = torch.sigmoid(self.fine_mix_logit)
        dual = coarse + ratio * detail
        keep = present.to(dual.dtype).unsqueeze(-1)
        return {"coarse": coarse * keep, "dual": dual * keep, "detail": detail * keep, "fine_ratio": ratio}


class GlobalCarrierAdapter(nn.Module):
    """Strict single-scale optical path used by the global-only ablation."""

    def forward(self, feat: Mapping[str, torch.Tensor], present: torch.Tensor) -> Dict[str, torch.Tensor]:
        coarse = feat["global_feature"] * present.to(feat["global_feature"].dtype).unsqueeze(-1)
        zero = coarse.new_zeros(())
        return {"coarse": coarse, "context": coarse, "detail": torch.zeros_like(coarse), "fine_ratio": zero}


class GlobalWeakScaleAdapter(nn.Module):
    """Project only the native global feature; no token or detail branch exists."""

    def __init__(self, native_dim: int, carrier_dim: int) -> None:
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(native_dim), nn.Linear(native_dim, carrier_dim))

    def forward(self, feat: Mapping[str, torch.Tensor], present: torch.Tensor) -> Dict[str, torch.Tensor]:
        coarse = self.project(feat["global_feature"])
        coarse = coarse * present.to(coarse.dtype).unsqueeze(-1)
        zero = coarse.new_zeros(())
        return {"coarse": coarse, "dual": coarse, "detail": torch.zeros_like(coarse), "fine_ratio": zero}


class ComplementResidual(nn.Module):
    def __init__(self, dim: int, bottleneck: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Linear(dim * 3, bottleneck),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck, dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, carrier: torch.Tensor, evidence: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(torch.cat([carrier, evidence, evidence - carrier], dim=-1)))


class SharedComplement(nn.Module):
    def __init__(self, dim: int, bottleneck: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim * 4),
            nn.Linear(dim * 4, bottleneck),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck, dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, carrier: torch.Tensor, msi: torch.Tensor, sar: torch.Tensor) -> torch.Tensor:
        x = torch.cat([carrier, msi, sar, (msi - sar).abs()], dim=-1)
        return torch.tanh(self.net(x))


class SingleMsiSharedComplement(nn.Module):
    """Joint MSI-SAR complement with one MSI copy: [msi, sar, |msi-sar|]."""

    def __init__(self, dim: int, bottleneck: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Linear(dim * 3, bottleneck),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck, dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, msi: torch.Tensor, sar: torch.Tensor) -> torch.Tensor:
        x = torch.cat([msi, sar, (msi - sar).abs()], dim=-1)
        return torch.tanh(self.net(x))


class ConditionalSarAcceptance(nn.Module):
    """Accept SAR residual groups only when they complement the OM context."""

    def __init__(self, groups: int, floor: float, init: float) -> None:
        super().__init__()
        if not 0.0 <= floor < 1.0:
            raise ValueError(f"sar_acceptance_floor must be in [0, 1), got {floor}")
        if not floor < init < 1.0:
            raise ValueError(f"sar_acceptance_init must be in (floor, 1), got {init}")
        self.groups = int(groups)
        self.floor = float(floor)
        self.norm = nn.LayerNorm(17)
        self.proj = nn.Linear(17, self.groups)
        nn.init.zeros_(self.proj.weight)
        ratio = (float(init) - self.floor) / (1.0 - self.floor)
        nn.init.constant_(self.proj.bias, torch.logit(torch.tensor(ratio)).item())

    def forward(self, evidence: torch.Tensor) -> torch.Tensor:
        gate = torch.sigmoid(self.proj(self.norm(evidence)))
        return self.floor + (1.0 - self.floor) * gate

    def expand(self, gates: torch.Tensor, dim: int) -> torch.Tensor:
        width = (dim + self.groups - 1) // self.groups
        return gates.repeat_interleave(width, dim=-1)[..., :dim]


class AvailabilityConditionedAdapter(nn.Module):
    """Adapt only incomplete non-optical paths without changing O or OMS."""

    def __init__(self, dim: int, bottleneck: int, dropout: float, scale_max: float) -> None:
        super().__init__()
        self.scale_max = float(scale_max)
        self.mask_embed = nn.Linear(3, 32, bias=False)
        self.net = nn.Sequential(
            nn.LayerNorm(dim + 32),
            nn.Linear(dim + 32, bottleneck),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck, dim),
        )
        self.scale_logit = nn.Parameter(torch.logit(torch.tensor(0.25)))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, feature: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        full = mask.sum(dim=1).gt(2.5)
        pure_optical = mask[:, 0].gt(0.5) & mask[:, 1:].sum(dim=1).lt(0.5)
        active = ~(full | pure_optical)
        condition = self.mask_embed(mask.float())
        residual = torch.tanh(self.net(torch.cat([feature, condition], dim=-1)))
        scale = torch.sigmoid(self.scale_logit) * self.scale_max
        return feature + active.to(feature.dtype).unsqueeze(-1) * scale * residual


class VisualFusion(nn.Module):
    """V8D complement routing in the verified optical discriminative space."""

    official_name = "VisualFusion-v9D-DiscriminativeCarrierComplement"

    def __init__(self, config: Optional[VisualFusionConfig] = None, **overrides) -> None:
        super().__init__()
        cfg = config or VisualFusionConfig()
        valid_fields = {field.name for field in fields(cfg)}
        unknown = sorted(set(overrides).difference(valid_fields))
        if unknown:
            raise TypeError(
                "Unknown VisualFusionConfig option(s): " + ", ".join(unknown)
            )
        self.config = replace(cfg, **overrides) if overrides else cfg
        cfg = self.config
        if cfg.output_dim != cfg.native_dim_optical or cfg.fusion_dim != cfg.native_dim_optical:
            raise ValueError("V9D requires output_dim=fusion_dim=native optical dimension for an identity carrier.")
        self.output_dim = cfg.output_dim
        self.fusion_dim = cfg.fusion_dim
        inverse = None
        if cfg.random_group_seed is not None:
            gen = torch.Generator().manual_seed(cfg.random_group_seed)
            inverse = torch.randperm(cfg.fusion_dim, generator=gen).argsort()
        self.register_buffer("inverse_groups", inverse, persistent=False)
        self.context_encoder = nn.Identity()
        self.logit_scale = nn.Parameter(torch.tensor(1.0 / 0.07).log(), requires_grad=False)
        self.score_guidance_enabled = False
        if cfg.use_dual_scale_detail:
            self.optical_scale = CarrierScaleAdapter(
                cfg.native_dim_optical, cfg.fine_bottleneck, cfg.token_budget_optical, cfg.dropout
            )
            self.msi_scale = WeakDualScaleAdapter(
                cfg.native_dim_msi, cfg.fusion_dim, cfg.fine_bottleneck,
                cfg.token_budget_msi, cfg.weak_fine_init, cfg.dropout,
            )
            self.sar_scale = WeakDualScaleAdapter(
                cfg.native_dim_sar, cfg.fusion_dim, cfg.fine_bottleneck,
                cfg.token_budget_sar, cfg.weak_fine_init, cfg.dropout,
            )
        else:
            self.optical_scale = GlobalCarrierAdapter()
            self.msi_scale = GlobalWeakScaleAdapter(cfg.native_dim_msi, cfg.fusion_dim)
            self.sar_scale = GlobalWeakScaleAdapter(cfg.native_dim_sar, cfg.fusion_dim)
        self.m_private = (
            ComplementResidual(cfg.fusion_dim, cfg.bottleneck, cfg.dropout)
            if cfg.use_optical_carrier_residual else None
        )
        self.s_private = (
            ComplementResidual(cfg.fusion_dim, cfg.bottleneck, cfg.dropout)
            if cfg.use_optical_carrier_residual else None
        )
        shared_cls = SingleMsiSharedComplement if cfg.single_msi_shared_complement else SharedComplement
        self.ms_shared = (
            shared_cls(cfg.fusion_dim, cfg.bottleneck, cfg.dropout)
            if cfg.use_optical_carrier_residual and cfg.use_shared_complement else None
        )
        self.router = (
            EvidenceGroupRouter(cfg.groups, cfg.dropout, mode=cfg.router_mode)
            if cfg.use_optical_carrier_residual and cfg.use_evidence_router else None
        )
        self.sar_acceptance = (
            ConditionalSarAcceptance(cfg.groups, cfg.sar_acceptance_floor, cfg.sar_acceptance_init)
            if cfg.use_optical_carrier_residual and cfg.use_evidence_router and cfg.use_sar_acceptance else None
        )
        self.missing_adapter = (
            AvailabilityConditionedAdapter(
                cfg.fusion_dim, cfg.bottleneck, cfg.dropout, cfg.missing_adapter_scale_max
            )
            if cfg.use_missing_adapter
            else None
        )
        budget_logit = logit_from_ratio(cfg.residual_budget_init, cfg.residual_budget_max)
        if cfg.use_optical_carrier_residual:
            self.residual_budget_logit = nn.Parameter(budget_logit)
        else:
            self.register_buffer("residual_budget_logit", budget_logit, persistent=True)
        # Runtime-only calibration knobs used during validation. Defaults
        # preserve the trained model exactly and are intentionally not saved.
        self.sar_private_scale = 1.0
        self.sar_shared_scale = 1.0

    @torch.no_grad()
    def initialize_discriminative_bridges(
        self,
        msi_weight: torch.Tensor,
        sar_weight: torch.Tensor,
    ) -> None:
        """Initialize weak projections from aligned Stage-1 classifier geometry."""
        optical_weight = self._optical_classifier_geometry
        if optical_weight.ndim != 2:
            raise RuntimeError("Optical classifier geometry must be a matrix.")
        for name, source in (("msi_scale", msi_weight), ("sar_scale", sar_weight)):
            if source.ndim != 2 or source.size(0) != optical_weight.size(0):
                raise RuntimeError(f"Invalid aligned classifier geometry for {name}: {tuple(source.shape)}")
            # The minimum-norm map preserves the hierarchy directions shared by
            # the official Stage-1 classifiers without adding a score-fusion path.
            solution = torch.linalg.lstsq(optical_weight.float(), source.float()).solution
            projector = getattr(self, name).project[1]
            if solution.shape != projector.weight.shape:
                raise RuntimeError(
                    f"Bridge shape mismatch for {name}: {tuple(solution.shape)} != {tuple(projector.weight.shape)}"
                )
            projector.weight.copy_(solution.to(projector.weight))
            projector.bias.zero_()

    def set_optical_classifier_geometry(self, weight: torch.Tensor) -> None:
        # Kept outside state_dict: this tensor is used only for deterministic initialization.
        self._optical_classifier_geometry = weight.detach().cpu()

    def _expand_groups(self, values: torch.Tensor, dim: int) -> torch.Tensor:
        width = (dim + self.config.groups - 1) // self.config.groups
        expanded = values.repeat_interleave(width, dim=-1)[..., :dim]
        return expanded if self.inverse_groups is None else expanded.index_select(-1, self.inverse_groups)

    @staticmethod
    def _available_features(feat: Mapping, present: torch.Tensor) -> dict:
        """Apply a per-sample modality mask to global features, local features, and taxonomy logits."""
        def keep(value):
            if not isinstance(value, torch.Tensor):
                return value
            missing = present.eq(0).view(-1, *([1] * (value.ndim - 1)))
            return value.masked_fill(missing, 0)

        result = {k: keep(feat.get(k)) for k in ("global_feature", "tokens")}
        if isinstance(feat.get("logits"), Mapping):
            result["logits"] = {k: keep(v) for k, v in feat["logits"].items()}
        return result

    @staticmethod
    def _evidence_mask(mask: torch.Tensor) -> torch.Tensor:
        """Build the evidence mask in the same 17-feature order as _evidence."""
        o, m, s = mask.gt(0).unbind(dim=1)
        om, os, ms = o & m, o & s, m & s
        return torch.stack([
            o, o, m, m, s, s, om, om, os, os, om, os, om, os, ms, ms, o & ms,
        ], dim=1)

    @staticmethod
    def _stats(feat: Mapping[str, torch.Tensor], batch: int, device: torch.device) -> torch.Tensor:
        logits = feat.get("logits")
        if not isinstance(logits, Mapping) or not isinstance(logits.get("species"), torch.Tensor):
            return torch.zeros(batch, 2, device=device)
        probs = F.softmax(logits["species"].float(), dim=-1)
        top2 = probs.topk(min(2, probs.size(-1)), dim=-1).values
        margin = top2[:, 0] - (top2[:, 1] if top2.size(1) > 1 else 0.0)
        return torch.stack([top2[:, 0], margin], dim=-1)

    @staticmethod
    def _species_probs(feat: Mapping[str, torch.Tensor], batch: int, device: torch.device) -> torch.Tensor:
        logits = feat.get("logits")
        if isinstance(logits, Mapping) and isinstance(logits.get("species"), torch.Tensor):
            return F.softmax(logits["species"].float(), dim=-1)
        return torch.full((batch, 1), 1.0, device=device)

    def _evidence(
        self,
        stats: torch.Tensor,
        optical_context: torch.Tensor,
        msi: torch.Tensor,
        sar: torch.Tensor,
        opt_feat: Mapping[str, torch.Tensor],
        msi_feat: Mapping[str, torch.Tensor],
        sar_feat: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        os, ms, ss = stats[:, 0:2], stats[:, 2:4], stats[:, 4:6]
        po = self._species_probs(opt_feat, optical_context.size(0), optical_context.device)
        pm = self._species_probs(msi_feat, optical_context.size(0), optical_context.device)
        ps = self._species_probs(sar_feat, optical_context.size(0), optical_context.device)
        # A branch without logits supplies a one-column placeholder. Expand it
        # before gathering a class selected by the other two branches.
        if po.size(-1) == 1:
            po = po.expand(-1, max(pm.size(-1), ps.size(-1)))
        agreement = torch.stack([
            F.cosine_similarity(po, pm, dim=-1),
            F.cosine_similarity(po, ps, dim=-1),
            F.cosine_similarity(pm, ps, dim=-1),
        ], dim=-1)
        weak_consensus = torch.sqrt((pm * ps).clamp_min(0.0))
        weak_choice = weak_consensus.argmax(dim=-1, keepdim=True)
        correction = torch.cat([
            weak_consensus.gather(1, weak_choice),
            po.gather(1, weak_choice),
        ], dim=-1)
        feature_cos = torch.stack([
            F.cosine_similarity(optical_context, msi, dim=-1),
            F.cosine_similarity(optical_context, sar, dim=-1),
        ], dim=-1)
        return torch.cat([os, ms, ss, ms - os, ss - os, feature_cos, agreement, correction], dim=-1)

    def encode_image(
        self,
        opt_feat: Mapping[str, torch.Tensor],
        msi_feat: Mapping[str, torch.Tensor],
        sar_feat: Mapping[str, torch.Tensor],
        geo: Optional[torch.Tensor] = None,
        geo_mask: Optional[torch.Tensor] = None,
        modality_mask: Optional[torch.Tensor] = None,
        score_prior: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        del geo, geo_mask, score_prior
        batch = opt_feat["global_feature"].size(0)
        device = opt_feat["global_feature"].device
        mask = torch.ones(batch, 3, device=device) if modality_mask is None else modality_mask.float().to(device)
        mask = mask.clamp(0.0, 1.0)
        op, mp, sp = mask.unbind(dim=1)
        if self.config.strict_missing_evidence:
            opt_feat = self._available_features(opt_feat, op)
            msi_feat = self._available_features(msi_feat, mp)
            sar_feat = self._available_features(sar_feat, sp)
        optical = self.optical_scale(opt_feat, op)
        msi = self.msi_scale(msi_feat, mp)
        sar = self.sar_scale(sar_feat, sp)
        o_context = optical["context"]
        o_carrier = o_context if self.config.use_context_carrier else optical["coarse"]
        m = msi["dual"]
        s = sar["dual"]

        weak_count = mp + sp
        weak_carrier = (mp[:, None] * m + sp[:, None] * s) / weak_count[:, None].clamp_min(1.0)
        carrier = op[:, None] * o_carrier + (1.0 - op[:, None]) * weak_carrier
        context = op[:, None] * o_context + (1.0 - op[:, None]) * weak_carrier
        if not self.config.use_optical_carrier_residual:
            count = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
            fused = finite((op[:, None] * o_context + mp[:, None] * m + sp[:, None] * s) / count)
            routes = torch.stack([mp, sp, mp * sp], dim=-1).unsqueeze(-1).expand(-1, -1, self.config.groups)
            strength = mask.sum(dim=1).gt(1).to(fused.dtype).unsqueeze(-1).expand(-1, self.config.groups)
            sar_acceptance = torch.ones(batch, self.config.groups, device=device, dtype=fused.dtype)
            uncertainty = torch.zeros(batch, device=device, dtype=fused.dtype)
            budget = torch.zeros(batch, device=device, dtype=fused.dtype)
            if self.missing_adapter is not None:
                fused = finite(self.missing_adapter(fused, mask))
            return self._build_output(
                fused, mask, o_carrier, m, s, routes, strength, sar_acceptance,
                uncertainty, budget, optical, msi, sar,
                {"O": opt_feat.get("logits"), "M": msi_feat.get("logits"), "S": sar_feat.get("logits")},
            )

        if self.m_private is None or self.s_private is None:
            raise RuntimeError("Complement residual modules are unavailable in carrier-residual mode.")
        dm = self.m_private(context, m) * mp[:, None]
        # O > MSI > SAR is the verified capability order.  SAR therefore
        # extracts evidence relative to MSI when it is available, and relative
        # to optical for OS.  This makes its OMS contribution incremental
        # instead of duplicating an already useful MSI correction.
        sar_context = context + mp[:, None] * (m - context)
        ds = self.s_private(sar_context, s) * sp[:, None] * float(self.sar_private_scale)
        shared_present = mp * sp * float(self.config.use_shared_complement)
        dms = torch.zeros_like(dm)
        if self.ms_shared is not None:
            shared_input = (m, s) if self.config.single_msi_shared_complement else (sar_context, m, s)
            dms = (
                self.ms_shared(*shared_input)
                * shared_present[:, None]
                * float(self.sar_shared_scale)
            )

        if self.router is not None or self.sar_acceptance is not None:
            stats = torch.cat([
                self._stats(opt_feat, batch, device),
                self._stats(msi_feat, batch, device),
                self._stats(sar_feat, batch, device),
            ], dim=-1)
            evidence = self._evidence(stats, o_context, m, s, opt_feat, msi_feat, sar_feat)
            if self.config.strict_missing_evidence:
                # Zero logits alone would yield uniform probabilities, not
                # absent evidence. Mask derived differences and agreements too.
                evidence = evidence.masked_fill(~self._evidence_mask(mask), 0)
                stats = evidence[:, :6]
        else:
            stats = torch.zeros(batch, 6, device=device, dtype=o_context.dtype)
            evidence = torch.zeros(batch, 17, device=device, dtype=o_context.dtype)
        allowed = torch.stack([mp, sp, shared_present], dim=-1)
        if self.router is not None:
            routes, strength = self.router(evidence.detach(), allowed)
            if self.config.equal_nonnull:
                # Reallocate weights only across non-empty paths while preserving each group total and its gradients.
                weights = allowed.to(routes.dtype).unsqueeze(-1)
                routes = routes.sum(1, keepdim=True) * weights / weights.sum(1, keepdim=True).clamp_min(1)
        else:
            routes = allowed.unsqueeze(-1).expand(-1, -1, self.config.groups)
            routes = routes / routes.sum(dim=1, keepdim=True).clamp_min(1.0)
            strength = allowed.any(dim=1, keepdim=True).to(routes.dtype).expand(-1, self.config.groups)
        gates = self._expand_groups(routes, self.fusion_dim)
        if self.sar_acceptance is not None:
            sar_acceptance = self.sar_acceptance(evidence.detach())
        else:
            sar_acceptance = torch.ones(batch, self.config.groups, device=device, dtype=gates.dtype)
        # OM is the verified strongest pair. The extra gate is active only for
        # OMS, so O/OM/OS/MS and all singleton paths remain structurally intact.
        oms_present = op * mp * sp
        sar_acceptance = 1.0 - oms_present[:, None] + oms_present[:, None] * sar_acceptance
        sar_acceptance_full = self._expand_groups(sar_acceptance, self.fusion_dim)
        strength_full = self._expand_groups(strength.unsqueeze(1), self.fusion_dim).squeeze(1)
        residual = (
            gates[:, 0] * dm
            + sar_acceptance_full * (gates[:, 1] * ds + gates[:, 2] * dms)
        )
        if self.router is not None:
            uncertainty = torch.sigmoid(
                (0.12 - stats[:, 1]) / max(float(self.config.evidence_temperature), 1e-4)
            )
            if self.config.strict_missing_evidence:
                uncertainty = uncertainty.masked_fill(op.eq(0), 0)
        else:
            uncertainty = torch.zeros_like(stats[:, 1])
        budget = torch.sigmoid(self.residual_budget_logit) * self.config.residual_budget_max
        budget = budget * (1.0 + self.config.uncertain_budget_boost * op * uncertainty)
        budget = budget * weak_count.gt(0).to(budget.dtype)
        fused = finite(carrier + budget[:, None] * strength_full * residual)
        singleton = mask.sum(dim=1).eq(1)
        fused = torch.where(singleton[:, None], carrier, fused)
        if self.missing_adapter is not None:
            fused = finite(self.missing_adapter(fused, mask))

        return self._build_output(
            fused, mask, o_carrier, m, s, routes, strength, sar_acceptance,
            uncertainty, budget, optical, msi, sar,
            {"O": opt_feat.get("logits"), "M": msi_feat.get("logits"), "S": sar_feat.get("logits")},
        )

    def _build_output(
        self,
        fused: torch.Tensor,
        mask: torch.Tensor,
        o_carrier: torch.Tensor,
        m: torch.Tensor,
        s: torch.Tensor,
        routes: torch.Tensor,
        strength: torch.Tensor,
        sar_acceptance: torch.Tensor,
        uncertainty: torch.Tensor,
        budget: torch.Tensor,
        optical: Mapping[str, torch.Tensor],
        msi: Mapping[str, torch.Tensor],
        sar: Mapping[str, torch.Tensor],
        unimodal_logits: Mapping[str, object],
    ) -> Dict[str, torch.Tensor]:
        op, mp, sp = mask.unbind(dim=1)
        groups = torch.stack([o_carrier, m, s, fused], dim=1)
        group_mask = torch.stack([op, mp, sp, mask.sum(dim=1).gt(1).float()], dim=1)
        normalized = F.normalize(fused, dim=-1)
        return {
            "image_feature": normalized,
            "classification_feature": fused,
            "pre_geo_image_feature": normalized,
            "fused_global_raw": fused,
            "fused_tokens": groups,
            "group_query_features": groups,
            "fine_group_features": groups,
            "coarse_group_features": groups,
            "group_query_mask": group_mask,
            "optical_global": o_carrier,
            "optical_coarse_feature": optical["coarse"],
            "msi_global": m,
            "sar_global": s,
            "branch_weights": torch.stack([torch.ones_like(mp), routes[:, 0].mean(-1), routes[:, 1].mean(-1)], dim=-1),
            "reliability_weights": routes.mean(dim=-1),
            "residual_gates": routes * strength.unsqueeze(1),
            "sar_acceptance": sar_acceptance,
            "residual_scale": budget,
            "dual_scale_mix": torch.stack([
                torch.full_like(msi["fine_ratio"], 0.15 if self.config.use_dual_scale_detail else 0.0),
                msi["fine_ratio"], sar["fine_ratio"]
            ], dim=-1),
            "score_prior": torch.zeros_like(mask),
            "moe_aux_loss": fused.new_zeros(()),
            "reliability_aux_loss": fused.new_zeros(()),
            "modality_mask": mask,
            "unimodal_logits": unimodal_logits,
            "optical_uncertainty": uncertainty.detach(),
            "residual_budget": budget.detach(),
            "diagnostics": {
                "fusion_variant": "visual_fusion_v9d_dcc",
                "carrier_space": "official_optical_discriminative_768d",
                "innovation_1": "identity_discriminative_carrier_dual_scale_complement",
                "innovation_2": "capability_ordered_coupled_null_complement_routing",
                "weak_evidence_order": "optical_then_msi_then_sar_increment",
                "singleton_path": "strict_residual_free_identity",
                "fusion_level": "feature",
            },
        }

    def forward(self, *args, **kwargs) -> Dict[str, torch.Tensor]:
        return self.encode_image(*args, **kwargs)

    def parameter_breakdown(self) -> Dict[str, Dict[str, float]]:
        scale_name = "dual_scale_adapters" if self.config.use_dual_scale_detail else "global_only_adapters"
        modules = {scale_name: nn.ModuleList([self.optical_scale, self.msi_scale, self.sar_scale])}
        if self.m_private is not None and self.s_private is not None:
            modules["private_complements"] = nn.ModuleList([self.m_private, self.s_private])
        if self.ms_shared is not None:
            modules["shared_complement"] = self.ms_shared
        if self.router is not None:
            modules["evidence_router"] = self.router
        if self.sar_acceptance is not None:
            modules["sar_acceptance"] = self.sar_acceptance
        if self.missing_adapter is not None:
            modules["missing_availability_adapter"] = self.missing_adapter
        result: Dict[str, Dict[str, float]] = {}
        total = trainable = 0
        for name, module in modules.items():
            count = sum(p.numel() for p in module.parameters())
            active = sum(p.numel() for p in module.parameters() if p.requires_grad)
            result[name] = {"total": count, "trainable": active, "trainable_ratio": 100.0 * active / max(count, 1)}
            total += count
            trainable += active
        budget_trainable = int(isinstance(self.residual_budget_logit, nn.Parameter) and self.residual_budget_logit.requires_grad)
        result["residual_budget"] = {
            "total": 1,
            "trainable": budget_trainable,
            "trainable_ratio": 100.0 * budget_trainable,
        }
        result["total"] = {
            "total": total + 1,
            "trainable": trainable + budget_trainable,
            "trainable_ratio": 100.0 * (trainable + budget_trainable) / max(total + 1, 1),
        }
        return result


__all__ = ["VisualFusion", "VisualFusionConfig"]
