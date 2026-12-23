"""ForestCLIP V25/V26: balanced multiscale residual feature fusion.

V25 is a feature-level fusion route designed after the V20-V24 failures:

  1. Do not fuse already geo/text-aligned SemCLIP embeddings.
  2. Avoid early global compression: preserve modality tokens, native
     early/mid-level tokens, pairwise interaction tokens and global summaries
     before bottleneck exchange.
  3. Use the V24-style balanced bottleneck route as the default current
     mainline, with optical-carrier residual fusion retained only as an
     explicit ablation.
  4. Add 27Geo only after the visual fusion feature is formed, matching the
     single-modal SemCLIP / GGT image-side geo recipe.

Input feature dictionaries follow the existing fusion training pipeline:
  optical: {"global_feature": [B, 768], "tokens": [B, No, 768],
            "mid_tokens": [B, No_mid, 768] optional}
  msi:     {"global_feature": [B, 512], "tokens": [B, Nm, 512],
            "early_tokens": [B, Ne, 512] optional,
            "mid_tokens": [B, Nm_mid, 512] optional,
            "spectral_feature": [B, 512], "decur_feature": [B, 512]}
  sar:     {"global_feature": [B, 1280], "tokens": [B, Ns, 1280],
            "mid_tokens": [B, Ns_mid, 1280] optional}

Output keeps the V18-compatible contract:
  image_feature: [B, 512] normalized fused feature for CLIP retrieval
  fused_tokens:  [B, Q, 512] balanced bottleneck visual tokens in the main route
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from forest_clip.model.encoder_geo_mlp import EncoderGeoMLP
from forest_clip.model.fusion.visual_fusion_primitives import (
    AttentionPool,
    ModalityTokenProjector,
    PairwiseInteractionTokens,
    _finite,
)
from forest_clip.model.semclip.single_modal_semclip import (
    GGTTextGeoContextEncoder,
    ImageGeoResidualFusion,
    ProjectionHead,
)

MODALITIES = ("optical", "msi", "sar")


def _scale_logit(value: float) -> torch.Tensor:
    """Initialize a bounded [0, 1] scalar with a trainable logit parameter."""
    init = torch.tensor(float(value), dtype=torch.float32).clamp(1e-4, 1.0 - 1e-4)
    return torch.logit(init)


def score_prior_from_logits(
    logits_by_modality: Mapping[str, torch.Tensor],
    modality_mask: Optional[torch.Tensor] = None,
    temperature: float = 0.35,
    eps: float = 1e-6,
) -> Optional[torch.Tensor]:
    """Build a per-sample reliability prior from frozen single-modal logits.
    
    Args:
        logits_by_modality: Mapping from modality name to class logits with shape [B, C].
        modality_mask: Availability mask with shape [B, 3].
    
    Returns:
        Reliability weights with shape [B, 3]."""
    parts: List[torch.Tensor] = []
    ref: Optional[torch.Tensor] = None
    for mod in MODALITIES:
        logits = logits_by_modality.get(mod)
        if not isinstance(logits, torch.Tensor):
            return None
        x = logits.float()
        ref = x
        prob = F.softmax(x, dim=-1)
        topk = prob.topk(min(2, prob.size(-1)), dim=-1).values
        conf = topk[:, 0]
        margin = topk[:, 0] - (topk[:, 1] if topk.size(1) > 1 else 0.0)
        entropy = -(prob * prob.clamp_min(eps).log()).sum(dim=-1)
        entropy = entropy / max(float(torch.log(torch.tensor(prob.size(-1), dtype=prob.dtype)).item()), eps)
        raw = 1.05 * conf + 0.85 * margin + 0.55 * (1.0 - entropy)
        parts.append(raw)
    if ref is None:
        return None
    prior_logits = torch.stack(parts, dim=-1)
    if modality_mask is None:
        mask = torch.ones_like(prior_logits)
    else:
        mask = modality_mask.float().to(device=prior_logits.device, dtype=prior_logits.dtype).clamp(0.0, 1.0)
    prior_logits = prior_logits.masked_fill(mask <= 0.0, -1e4)
    prior = F.softmax(prior_logits / max(float(temperature), eps), dim=-1)
    prior = prior * mask
    denom = prior.sum(dim=-1, keepdim=True)
    fallback = mask / mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
    prior = torch.where(denom > eps, prior / denom.clamp_min(eps), fallback)
    return prior


# V24-style balanced bottleneck components are embedded here so V25/V26
# remain self-contained after older exploratory fusion files are archived.

class BottleneckExchangeBlock(nn.Module):
    """Attention bottleneck block for multimodal token exchange.

    Bottleneck tokens first self-attend, then read source modality/geo tokens.
    Source tokens then read the bottleneck back. This follows the attention
    bottleneck idea used in mainstream multimodal transformers, while keeping
    the number of trainable interaction tokens small.
    """

    def __init__(self, dim: int = 512, heads: int = 8, mlp_ratio: float = 4.0, dropout: float = 0.08):
        super().__init__()
        self.dim = int(dim)
        hidden = int(dim * mlp_ratio)
        self.bn_self_ln = nn.LayerNorm(dim)
        self.bn_self_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.bn_cross_q = nn.LayerNorm(dim)
        self.bn_cross_kv = nn.LayerNorm(dim)
        self.bn_cross_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.bn_ffn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
        )

        self.src_cross_q = nn.LayerNorm(dim)
        self.src_cross_kv = nn.LayerNorm(dim)
        self.src_cross_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.src_ffn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
        )
        adapter_hidden = max(dim // 8, 16)
        self.bottleneck_adapter = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, adapter_hidden, bias=False),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(adapter_hidden, dim, bias=False),
        )
        self.source_adapter = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, adapter_hidden, bias=False),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(adapter_hidden, dim, bias=False),
        )
        nn.init.zeros_(self.bottleneck_adapter[-1].weight)
        nn.init.zeros_(self.source_adapter[-1].weight)

    def forward(
        self,
        bottleneck: torch.Tensor,
        source: torch.Tensor,
        cross_attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b = bottleneck + self.bn_self_attn(
            self.bn_self_ln(bottleneck),
            self.bn_self_ln(bottleneck),
            self.bn_self_ln(bottleneck),
            need_weights=False,
        )[0]
        b = b + self.bn_cross_attn(
            self.bn_cross_q(b),
            self.bn_cross_kv(source),
            self.bn_cross_kv(source),
            attn_mask=cross_attn_mask,
            need_weights=False,
        )[0]
        b = b + self.bn_ffn(b)

        s = source + self.src_cross_attn(
            self.src_cross_q(source),
            self.src_cross_kv(b),
            self.src_cross_kv(b),
            need_weights=False,
        )[0]
        s = s + self.src_ffn(s)
        b = b + self.bottleneck_adapter(b)
        s = s + self.source_adapter(s)
        return b, s


class ModalityReliabilityGate(nn.Module):
    """Feature-space reliability gate for O/M/S modality summaries.

    The gate sees modality global features, availability mask, feature norms,
    and pairwise agreement. Missing modalities are masked out.
    The returned auxiliary loss discourages collapse when multiple modalities
    are available, but correctly allows one-hot routing for single-modality use.
    """

    def __init__(
        self,
        dim: int = 512,
        hidden: int = 256,
        dropout: float = 0.08,
        optical_bias: float = 1.4,
        msi_bias: float = 0.35,
        sar_bias: float = -0.25,
        temperature: float = 1.0,
    ):
        super().__init__()
        self.temperature = float(max(temperature, 1e-3))
        # stats = mask(3) + n_mods(1) + norms(3) + agreement(3) + masked_norms(3)
        stat_dim = 13
        self.net = nn.Sequential(
            nn.LayerNorm(dim * 3 + stat_dim),
            nn.Linear(dim * 3 + stat_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 3),
        )
        self.register_buffer(
            "prior",
            torch.tensor([float(optical_bias), float(msi_bias), float(sar_bias)]),
            persistent=False,
        )

    def forward(
        self,
        o: torch.Tensor,
        m: torch.Tensor,
        s: torch.Tensor,
        modality_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mask = modality_mask.float().to(device=o.device, dtype=o.dtype).clamp(0.0, 1.0)
        norms = torch.stack([o.norm(dim=-1), m.norm(dim=-1), s.norm(dim=-1)], dim=-1)
        agree = torch.stack(
            [
                F.cosine_similarity(o, m, dim=-1),
                F.cosine_similarity(o, s, dim=-1),
                F.cosine_similarity(m, s, dim=-1),
            ],
            dim=-1,
        )
        n_mods = mask.sum(dim=-1, keepdim=True)
        stats = torch.cat([mask, n_mods / 3.0, norms, agree, mask * norms], dim=-1)
        gate_in = torch.cat([o, m, s, stats.to(dtype=o.dtype)], dim=-1)
        logits = self.net(gate_in) + self.prior.to(device=o.device, dtype=o.dtype)
        logits = logits.masked_fill(mask <= 0.0, -1e4)
        weights = F.softmax(logits / self.temperature, dim=-1)

        ent = -(weights.clamp_min(1e-8) * weights.clamp_min(1e-8).log()).sum(dim=-1)
        max_ent = mask.sum(dim=-1).clamp_min(1.0).log()
        valid = max_ent > 1e-8
        aux = torch.where(valid, 1.0 - (ent / max_ent.clamp_min(1e-8)).clamp(0.0, 1.0), torch.zeros_like(ent)).mean()
        return weights, aux


class ConditionalMissingCompletion(nn.Module):
    """Generate missing modality proxies from available modality summaries.

    This keeps missing-modality handling inside the fusion model. A missing
    branch is not represented by a free constant token only; it is conditioned
    on the currently available O/M/S global features and the availability mask.
    """

    def __init__(self, dim: int = 512, hidden: int = 512, dropout: float = 0.08):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim * 3 + 3),
            nn.Linear(dim * 3 + 3, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim * 3),
        )
        self.gate = nn.Sequential(
            nn.LayerNorm(dim * 3 + 3),
            nn.Linear(dim * 3 + 3, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 3),
        )

    def forward(
        self,
        o: torch.Tensor,
        m: torch.Tensor,
        s: torch.Tensor,
        modality_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mask = modality_mask.float().to(device=o.device, dtype=o.dtype).clamp(0.0, 1.0)
        src = torch.cat([o * mask[:, 0:1], m * mask[:, 1:2], s * mask[:, 2:3], mask], dim=-1)
        delta = torch.tanh(self.net(src)).view(o.size(0), 3, o.size(-1))
        gate = torch.sigmoid(self.gate(src)).unsqueeze(-1) * (1.0 - mask.unsqueeze(-1))
        stack = torch.stack([o, m, s], dim=1)
        completed = stack * mask.unsqueeze(-1) + delta * gate
        return completed[:, 0], completed[:, 1], completed[:, 2], gate.squeeze(-1)


class ComplementarityPairwiseGate(nn.Module):
    """Conditionally scale OM/OS/MS interaction tokens.

    The gate is intentionally lightweight. It sees global modality summaries,
    availability, feature norms and pairwise agreement, then outputs three
    positive scales for OM, OS and MS tokens. This lets the fusion encoder
    amplify pairwise evidence on samples where auxiliary modalities look
    complementary, instead of treating all pairwise tokens as equally useful.
    """

    def __init__(
        self,
        dim: int = 512,
        hidden: int = 256,
        dropout: float = 0.08,
        min_scale: float = 0.15,
        max_scale: float = 1.35,
    ):
        super().__init__()
        self.min_scale = float(max(0.0, min_scale))
        self.max_scale = float(max(self.min_scale, max_scale))
        # stats = mask(3) + n_mods(1) + norms(3) + agreement(3)
        stat_dim = 10
        self.net = nn.Sequential(
            nn.LayerNorm(dim * 3 + stat_dim),
            nn.Linear(dim * 3 + stat_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 3),
        )
        self.register_buffer("pair_prior", torch.tensor([0.15, -0.05, -0.15]), persistent=False)

    def forward(
        self,
        o: torch.Tensor,
        m: torch.Tensor,
        s: torch.Tensor,
        modality_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mask = modality_mask.float().to(device=o.device, dtype=o.dtype).clamp(0.0, 1.0)
        norms = torch.stack([o.norm(dim=-1), m.norm(dim=-1), s.norm(dim=-1)], dim=-1)
        agree = torch.stack(
            [
                F.cosine_similarity(o, m, dim=-1),
                F.cosine_similarity(o, s, dim=-1),
                F.cosine_similarity(m, s, dim=-1),
            ],
            dim=-1,
        )
        n_mods = mask.sum(dim=-1, keepdim=True)
        stats = torch.cat([mask, n_mods / 3.0, norms, agree], dim=-1)
        logits = self.net(torch.cat([o, m, s, stats.to(dtype=o.dtype)], dim=-1))
        logits = logits + self.pair_prior.to(device=o.device, dtype=o.dtype)
        pair_mask = torch.stack(
            [mask[:, 0] * mask[:, 1], mask[:, 0] * mask[:, 2], mask[:, 1] * mask[:, 2]],
            dim=-1,
        )
        raw = torch.sigmoid(logits)
        scales = self.min_scale + (self.max_scale - self.min_scale) * raw
        scales = scales * pair_mask
        # Diagnostic only. Keep it non-regularizing by returning zero loss.
        aux = scales.new_tensor(0.0)
        return scales, aux


class MaskConditionedAnchorResidualFusion(nn.Module):
    """Optical-anchored residual fusion with modality-count dependent capacity.

    V23 used one global residual cap, which can over-protect the optical path
    and under-release OMS complementarity. V24 keeps optical anchoring but gives
    single-, two- and three-modality inputs different residual ceilings:

      O-only: small residual, mostly preserve the available branch.
      two-modal: medium residual.
      OMS: large residual, allowing the bottleneck to express complementarity.
    """

    def __init__(
        self,
        dim: int = 512,
        dropout: float = 0.08,
        residual_init: float = 0.18,
        single_residual_max: float = 0.28,
        two_residual_max: float = 0.55,
        full_residual_max: float = 0.80,
        optical_bias: float = 1.4,
        msi_bias: float = 0.45,
        sar_bias: float = -0.05,
    ):
        super().__init__()
        self.dim = int(dim)
        self.single_residual_max = float(max(0.0, single_residual_max))
        self.two_residual_max = float(max(self.single_residual_max, two_residual_max))
        self.full_residual_max = float(max(self.two_residual_max, full_residual_max))
        self.branch_gate = nn.Sequential(
            nn.LayerNorm(dim * 3 + 3),
            nn.Linear(dim * 3 + 3, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 3),
        )
        self.residual_proj = nn.Sequential(
            nn.LayerNorm(dim * 3 + 3),
            nn.Linear(dim * 3 + 3, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        self.residual_gate = nn.Sequential(
            nn.LayerNorm(dim * 3 + 3),
            nn.Linear(dim * 3 + 3, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, 1),
        )
        self.out_ln = nn.LayerNorm(dim)
        self.residual_scale = nn.Parameter(torch.tensor(float(residual_init)))
        self.register_buffer(
            "gate_prior",
            torch.tensor([float(optical_bias), float(msi_bias), float(sar_bias)]),
            persistent=False,
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in [self.branch_gate, self.residual_proj, self.residual_gate]:
            for m in module.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
        final_gate = self.residual_gate[-1]
        if isinstance(final_gate, nn.Linear) and final_gate.bias is not None:
            nn.init.constant_(final_gate.bias, -1.2)

    def forward(
        self,
        optical_global: torch.Tensor,
        msi_global: torch.Tensor,
        sar_global: torch.Tensor,
        token_global: torch.Tensor,
        modality_mask: torch.Tensor,
        branch_weights: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mask = modality_mask.float().to(device=token_global.device, dtype=token_global.dtype).clamp(0.0, 1.0)
        branch = torch.stack([optical_global, msi_global, sar_global], dim=1)
        gate_in = torch.cat([optical_global, msi_global, sar_global, mask], dim=-1)
        if branch_weights is None:
            logits = self.branch_gate(gate_in) + self.gate_prior.to(device=token_global.device, dtype=token_global.dtype)
            logits = logits.masked_fill(mask <= 0.0, -1e4)
            weights = F.softmax(logits, dim=-1)
        else:
            weights = branch_weights.to(device=token_global.device, dtype=token_global.dtype) * mask
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        anchor = (weights.unsqueeze(-1) * branch).sum(dim=1)

        residual_in = torch.cat([anchor, token_global, token_global - anchor, mask], dim=-1)
        residual = torch.tanh(self.residual_proj(residual_in))
        gate = torch.sigmoid(self.residual_gate(residual_in))

        n_mods = mask.sum(dim=-1, keepdim=True)
        cap = torch.where(
            n_mods >= 2.5,
            torch.full_like(n_mods, self.full_residual_max),
            torch.where(
                n_mods >= 1.5,
                torch.full_like(n_mods, self.two_residual_max),
                torch.full_like(n_mods, self.single_residual_max),
            ),
        )
        base_scale = torch.sigmoid(self.residual_scale).view(1, 1)
        scale = base_scale * cap
        fused = self.out_ln(anchor + scale * gate * residual)
        return fused, weights, (scale * gate).squeeze(-1)


class EvidenceConditionedAuxGate(nn.Module):
    """Gate auxiliary residuals using modality evidence available at inference.

    No manual reliability labels are required. The gate sees projected global
    features, modality availability, feature norms and pairwise agreement. It
    outputs positive scales for M->O, S->O and pairwise->O residual paths.
    """

    def __init__(
        self,
        dim: int = 512,
        hidden: int = 256,
        dropout: float = 0.08,
        min_scale: float = 0.05,
        max_scale: float = 1.65,
        optical_bias: float = 1.2,
        msi_bias: float = 0.35,
        sar_bias: float = -0.10,
        score_guidance_enabled: bool = False,
        score_guidance_strength: float = 0.0,
        score_guidance_eps: float = 1e-6,
    ):
        super().__init__()
        self.min_scale = float(max(0.0, min_scale))
        self.max_scale = float(max(self.min_scale, max_scale))
        self.score_guidance_enabled = bool(score_guidance_enabled)
        self.score_guidance_strength = float(max(0.0, min(score_guidance_strength, 1.0)))
        self.score_guidance_eps = float(max(score_guidance_eps, 1e-8))
        # mask(3) + n_mods(1) + norms(3) + agreement(3)
        stat_dim = 10
        self.net = nn.Sequential(
            nn.LayerNorm(dim * 3 + stat_dim),
            nn.Linear(dim * 3 + stat_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 3),
        )
        # M residual is allowed more than SAR by default; pairwise path starts
        # moderately positive because it represents explicit complementarity.
        self.register_buffer(
            "prior",
            torch.tensor([float(msi_bias), float(sar_bias), 0.20], dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "branch_prior",
            torch.tensor([float(optical_bias), float(msi_bias), float(sar_bias)], dtype=torch.float32),
            persistent=False,
        )

    def forward(
        self,
        o: torch.Tensor,
        m: torch.Tensor,
        s: torch.Tensor,
        modality_mask: torch.Tensor,
        score_prior: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mask = modality_mask.float().to(device=o.device, dtype=o.dtype).clamp(0.0, 1.0)
        prior = None
        if self.score_guidance_enabled and score_prior is not None:
            prior = score_prior.float().to(device=o.device, dtype=o.dtype).clamp_min(0.0) * mask
            prior = prior / prior.sum(dim=-1, keepdim=True).clamp_min(self.score_guidance_eps)
        norms = torch.stack([o.norm(dim=-1), m.norm(dim=-1), s.norm(dim=-1)], dim=-1)
        agree = torch.stack(
            [
                F.cosine_similarity(o, m, dim=-1),
                F.cosine_similarity(o, s, dim=-1),
                F.cosine_similarity(m, s, dim=-1),
            ],
            dim=-1,
        )
        n_mods = mask.sum(dim=-1, keepdim=True)
        stats = torch.cat([mask, n_mods / 3.0, norms, agree], dim=-1)
        logits = self.net(torch.cat([o, m, s, stats.to(dtype=o.dtype)], dim=-1))
        logits = logits + self.prior.to(device=o.device, dtype=o.dtype)
        if prior is not None and self.score_guidance_strength > 0:
            prior_logits = torch.log(prior.clamp_min(self.score_guidance_eps))
            path_bias = torch.stack(
                [
                    prior_logits[:, 1] - prior_logits[:, 0],
                    prior_logits[:, 2] - prior_logits[:, 0],
                    torch.maximum(prior_logits[:, 1], prior_logits[:, 2]) - prior_logits[:, 0],
                ],
                dim=-1,
            )
            logits = logits + self.score_guidance_strength * path_bias
        path_mask = torch.stack(
            [mask[:, 0] * mask[:, 1], mask[:, 0] * mask[:, 2], (n_mods[:, 0] >= 2).to(o.dtype)],
            dim=-1,
        )
        raw = torch.sigmoid(logits)
        scales = self.min_scale + (self.max_scale - self.min_scale) * raw
        scales = scales * path_mask

        branch_logits = self.branch_prior.to(device=o.device, dtype=o.dtype).view(1, 3)
        if prior is not None and self.score_guidance_strength > 0:
            branch_logits = branch_logits + self.score_guidance_strength * torch.log(prior.clamp_min(self.score_guidance_eps))
        branch_logits = branch_logits.masked_fill(mask <= 0.0, -1e4)
        branch_weights = F.softmax(branch_logits, dim=-1)
        return scales, branch_weights


class OpticalCarrierResidualBlock(nn.Module):
    """Update optical carrier tokens with MSI/SAR residual evidence.

    Shapes:
      o_tokens: [B, No, D]
      m_tokens: [B, Nm, D]
      s_tokens: [B, Ns, D]
      pair_tokens: [B, 3, D] or None
      aux_scales: [B, 3] for M, S, pair residual paths
    """

    def __init__(self, dim: int = 512, heads: int = 8, dropout: float = 0.08):
        super().__init__()
        self.o_self_ln = nn.LayerNorm(dim)
        self.o_self_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)

        self.o_q_m = nn.LayerNorm(dim)
        self.m_kv = nn.LayerNorm(dim)
        self.m_cross = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)

        self.o_q_s = nn.LayerNorm(dim)
        self.s_kv = nn.LayerNorm(dim)
        self.s_cross = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)

        self.o_q_pair = nn.LayerNorm(dim)
        self.pair_kv = nn.LayerNorm(dim)
        self.pair_cross = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)

        self.res_proj_m = self._adapter(dim, dropout)
        self.res_proj_s = self._adapter(dim, dropout)
        self.res_proj_pair = self._adapter(dim, dropout)
        self.ffn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
        )
        self.out_ln = nn.LayerNorm(dim)

    @staticmethod
    def _adapter(dim: int, dropout: float) -> nn.Sequential:
        hidden = max(dim // 4, 64)
        module = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden, bias=False),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim, bias=False),
        )
        nn.init.zeros_(module[-1].weight)
        return module

    def forward(
        self,
        o_tokens: torch.Tensor,
        m_tokens: torch.Tensor,
        s_tokens: torch.Tensor,
        pair_tokens: Optional[torch.Tensor],
        aux_scales: torch.Tensor,
    ) -> torch.Tensor:
        x = o_tokens + self.o_self_attn(
            self.o_self_ln(o_tokens),
            self.o_self_ln(o_tokens),
            self.o_self_ln(o_tokens),
            need_weights=False,
        )[0]

        m_delta = self.m_cross(self.o_q_m(x), self.m_kv(m_tokens), self.m_kv(m_tokens), need_weights=False)[0]
        s_delta = self.s_cross(self.o_q_s(x), self.s_kv(s_tokens), self.s_kv(s_tokens), need_weights=False)[0]

        x = x + aux_scales[:, 0].view(-1, 1, 1) * self.res_proj_m(m_delta)
        x = x + aux_scales[:, 1].view(-1, 1, 1) * self.res_proj_s(s_delta)
        if pair_tokens is not None and pair_tokens.numel() > 0:
            p_delta = self.pair_cross(
                self.o_q_pair(x),
                self.pair_kv(pair_tokens),
                self.pair_kv(pair_tokens),
                need_weights=False,
            )[0]
            x = x + aux_scales[:, 2].view(-1, 1, 1) * self.res_proj_pair(p_delta)
        x = x + self.ffn(x)
        return self.out_ln(x)


class OpticalAnchoredTokenFusion(nn.Module):
    """Pool optical-centered tokens and apply a bounded feature residual."""

    def __init__(
        self,
        dim: int = 512,
        dropout: float = 0.08,
        residual_init: float = 0.20,
        single_residual_max: float = 0.18,
        two_residual_max: float = 0.55,
        full_residual_max: float = 0.78,
    ):
        super().__init__()
        self.single_residual_max = float(max(0.0, single_residual_max))
        self.two_residual_max = float(max(self.single_residual_max, two_residual_max))
        self.full_residual_max = float(max(self.two_residual_max, full_residual_max))
        self.pool = AttentionPool(dim, dropout)
        self.residual_proj = nn.Sequential(
            nn.LayerNorm(dim * 3 + 3),
            nn.Linear(dim * 3 + 3, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        self.residual_gate = nn.Sequential(
            nn.LayerNorm(dim * 3 + 3),
            nn.Linear(dim * 3 + 3, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, 1),
        )
        self.out_ln = nn.LayerNorm(dim)
        self.residual_scale = nn.Parameter(torch.tensor(float(residual_init)))
        self._init_weights()

    def _init_weights(self) -> None:
        for module in [self.residual_proj, self.residual_gate]:
            for m in module.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
        final_gate = self.residual_gate[-1]
        if isinstance(final_gate, nn.Linear) and final_gate.bias is not None:
            nn.init.constant_(final_gate.bias, -0.8)

    def forward(
        self,
        carrier_tokens: torch.Tensor,
        optical_global: torch.Tensor,
        branch_anchor: torch.Tensor,
        modality_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        token_global = self.pool(carrier_tokens)
        mask = modality_mask.float().to(device=token_global.device, dtype=token_global.dtype).clamp(0.0, 1.0)
        residual_in = torch.cat(
            [optical_global, branch_anchor, token_global - optical_global, mask],
            dim=-1,
        )
        residual = torch.tanh(self.residual_proj(residual_in))
        gate = torch.sigmoid(self.residual_gate(residual_in))
        n_mods = mask.sum(dim=-1, keepdim=True)
        cap = torch.where(
            n_mods >= 2.5,
            torch.full_like(n_mods, self.full_residual_max),
            torch.where(
                n_mods >= 1.5,
                torch.full_like(n_mods, self.two_residual_max),
                torch.full_like(n_mods, self.single_residual_max),
            ),
        )
        scale = torch.sigmoid(self.residual_scale).view(1, 1) * cap
        fused = self.out_ln(optical_global + scale * gate * residual)
        return fused, token_global, (scale * gate).squeeze(-1)


class ScoreGuidedReliabilityGate(ModalityReliabilityGate):
    """V24-style reliability gate with optional V26 score-prior bias.

    The main prediction still comes from fused visual features.  The score
    prior only nudges the branch gate when frozen single-modal evidence is
    available, so V26 remains feature-fusion first rather than score fusion.
    """

    def __init__(
        self,
        *args,
        score_guidance_enabled: bool = False,
        score_guidance_strength: float = 0.0,
        score_guidance_floor: float = 0.0,
        score_guidance_eps: float = 1e-6,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.score_guidance_enabled = bool(score_guidance_enabled)
        self.score_guidance_strength = float(max(0.0, min(score_guidance_strength, 1.0)))
        self.score_guidance_floor = float(max(0.0, min(score_guidance_floor, 0.30)))
        self.score_guidance_eps = float(max(score_guidance_eps, 1e-8))

    def forward(
        self,
        o: torch.Tensor,
        m: torch.Tensor,
        s: torch.Tensor,
        modality_mask: torch.Tensor,
        score_prior: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mask = modality_mask.float().to(device=o.device, dtype=o.dtype).clamp(0.0, 1.0)
        norms = torch.stack([o.norm(dim=-1), m.norm(dim=-1), s.norm(dim=-1)], dim=-1)
        agree = torch.stack(
            [
                F.cosine_similarity(o, m, dim=-1),
                F.cosine_similarity(o, s, dim=-1),
                F.cosine_similarity(m, s, dim=-1),
            ],
            dim=-1,
        )
        n_mods = mask.sum(dim=-1, keepdim=True)
        stats = torch.cat([mask, n_mods / 3.0, norms, agree, mask * norms], dim=-1)
        gate_in = torch.cat([o, m, s, stats.to(dtype=o.dtype)], dim=-1)
        logits = self.net(gate_in) + self.prior.to(device=o.device, dtype=o.dtype)
        if self.score_guidance_enabled and score_prior is not None and self.score_guidance_strength > 0:
            prior = score_prior.float().to(device=o.device, dtype=o.dtype).clamp_min(0.0) * mask
            prior = prior / prior.sum(dim=-1, keepdim=True).clamp_min(self.score_guidance_eps)
            logits = logits + self.score_guidance_strength * torch.log(prior.clamp_min(self.score_guidance_eps))
        logits = logits.masked_fill(mask <= 0.0, -1e4)
        weights = F.softmax(logits / self.temperature, dim=-1)
        if self.score_guidance_floor > 0.0:
            aux_mask = mask.clone()
            aux_mask[:, 0] = 0.0
            has_aux = aux_mask.sum(dim=-1, keepdim=True) > 0.5
            if score_prior is not None:
                aux_prior = score_prior.float().to(device=o.device, dtype=o.dtype).clamp_min(0.0) * aux_mask
            else:
                aux_prior = aux_mask
            aux_prior = aux_prior / aux_prior.sum(dim=-1, keepdim=True).clamp_min(self.score_guidance_eps)
            floor = torch.where(
                has_aux,
                torch.full_like(aux_prior[:, :1], self.score_guidance_floor),
                torch.zeros_like(aux_prior[:, :1]),
            )
            weights = (1.0 - floor) * weights + floor * aux_prior
            weights = weights * mask
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(self.score_guidance_eps)

        ent = -(weights.clamp_min(1e-8) * weights.clamp_min(1e-8).log()).sum(dim=-1)
        max_ent = mask.sum(dim=-1).clamp_min(1.0).log()
        valid = max_ent > 1e-8
        aux = torch.where(
            valid,
            1.0 - (ent / max_ent.clamp_min(1e-8)).clamp(0.0, 1.0),
            torch.zeros_like(ent),
        ).mean()
        return weights, aux


class ForestCLIPOCMRFV25(nn.Module):
    """Balanced multiscale residual fusion before SemCLIP alignment."""

    official_name = "ForestCLIP-OCMRF-V25"

    def __init__(
        self,
        ggt_checkpoint_path: str,
        clip_model_name: str,
        text_dim: int = 512,
        common_dim: int = 512,
        num_fusion_queries: int = 16,  # accepted for config compatibility
        native_dims: Optional[Mapping[str, int]] = None,
        num_layers: int = 2,
        num_heads: int = 8,
        num_routed_experts: int = 5,  # accepted for config compatibility
        num_shared_experts: int = 1,  # accepted for config compatibility
        use_moe: bool = False,        # accepted for config compatibility
        moe_gate_temperature: float = 1.0,
        moe_gate_dropout: float = 0.0,  # accepted for config compatibility
        use_global_summary_tokens: bool = True,
        use_pairwise_interaction_tokens: bool = True,
        tune_text: str = "frozen",
        tune_geo: str = "frozen",
        dropout: float = 0.08,
        local_files_only: bool = True,
        image_geo_fusion_mode: str = "ggt_concat",
        use_image_geo: bool = True,
        use_geo_tokens: Optional[bool] = None,
        use_final_geo_fusion: Optional[bool] = None,
        geo_residual_scale_max: float = 0.10,
        prompt_style: str = "sentence",
        text_context_mode: str = "sentence",
        taxonomy_weight: float = 1.0,
        description_weight: float = 0.0,
        use_missing_tokens: bool = False,
        use_missing_completion: bool = False,
        token_budget_optical: Optional[int] = None,
        token_budget_msi: Optional[int] = None,
        token_budget_sar: Optional[int] = None,
        use_multilevel_tokens: bool = True,
        mid_token_budget_optical: int = 12,
        early_token_budget_msi: int = 16,
        mid_token_budget_msi: int = 8,
        mid_token_budget_sar: int = 9,
        early_token_scale_init: float = 0.35,
        mid_token_scale_init: float = 0.45,
        use_optical_anchor: bool = True,  # always true in V25, kept for CLI compatibility
        anchor_residual_init: float = 0.18,
        anchor_residual_max: float = 0.60,  # accepted for compatibility
        anchor_optical_bias: float = 1.4,
        anchor_msi_bias: float = 0.35,
        anchor_sar_bias: float = -0.10,
        use_complementarity_pairwise_gate: bool = True,
        pairwise_gate_min_scale: float = 0.05,
        pairwise_gate_max_scale: float = 1.65,
        use_mask_conditioned_residual: bool = True,  # always true in V25
        single_residual_max: float = 0.18,
        two_residual_max: float = 0.55,
        full_residual_max: float = 0.78,
        score_guidance_enabled: bool = False,
        score_guidance_strength: float = 0.0,
        score_guidance_floor: float = 0.0,
        score_guided_pool_strength: float = 0.0,
        optical_output_skip: float = 0.0,
        use_grouped_bottleneck: bool = False,
        grouped_queries_optical: int = 6,
        grouped_queries_msi: int = 4,
        grouped_queries_sar: int = 2,
        grouped_queries_cross: int = 4,
        use_mix_gate: bool = False,
        fixed_bottleneck_mix: float = 0.75,
        use_alignment_adapter: bool = False,
        alignment_adapter_scale: float = 0.0,
        fusion_center: str = "balanced_bottleneck",
    ):
        super().__init__()
        del text_dim, num_routed_experts, num_shared_experts, use_moe
        del moe_gate_dropout, use_optical_anchor, anchor_residual_max, use_mask_conditioned_residual
        self.common_dim = int(common_dim)
        self.num_fusion_queries = int(num_fusion_queries)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.use_image_geo = bool(use_image_geo)
        self.use_geo_tokens = bool(False if use_geo_tokens is None else use_geo_tokens)
        self.use_final_geo_fusion = bool(use_image_geo if use_final_geo_fusion is None else use_final_geo_fusion)
        self.geo_residual_scale_max = float(max(0.0, geo_residual_scale_max))
        self.use_global_summary_tokens = bool(use_global_summary_tokens)
        self.use_pairwise_interaction_tokens = bool(use_pairwise_interaction_tokens)
        self.use_complementarity_pairwise_gate = bool(use_complementarity_pairwise_gate)
        self.use_missing_tokens = bool(use_missing_tokens)
        self.use_missing_completion = bool(use_missing_completion)
        self.use_multilevel_tokens = bool(use_multilevel_tokens)
        self.score_guidance_enabled = bool(score_guidance_enabled)
        self.score_guidance_strength = float(max(0.0, min(score_guidance_strength, 1.0)))
        self.score_guidance_floor = float(max(0.0, min(score_guidance_floor, 0.30)))
        self.score_guided_pool_strength = float(max(0.0, min(score_guided_pool_strength, 1.0)))
        self.optical_output_skip = float(max(0.0, min(optical_output_skip, 0.5)))
        self.use_grouped_bottleneck = bool(use_grouped_bottleneck)
        grouped_counts = {
            "optical": max(0, int(grouped_queries_optical)),
            "msi": max(0, int(grouped_queries_msi)),
            "sar": max(0, int(grouped_queries_sar)),
            "cross": max(0, int(grouped_queries_cross)),
        }
        if self.use_grouped_bottleneck:
            requested_queries = sum(grouped_counts.values())
            if requested_queries != self.num_fusion_queries:
                grouped_counts["cross"] = max(0, self.num_fusion_queries - sum(
                    grouped_counts[k] for k in ("optical", "msi", "sar")
                ))
        self.grouped_query_counts = grouped_counts
        self.use_mix_gate = bool(use_mix_gate)
        self.fixed_bottleneck_mix = float(max(0.0, min(fixed_bottleneck_mix, 1.0)))
        self.use_alignment_adapter = bool(use_alignment_adapter)
        self.alignment_adapter_scale = float(max(0.0, min(alignment_adapter_scale, 0.5)))
        self.geo_fusion_weight = 1.0
        self.fusion_center = str(fusion_center or "balanced_bottleneck").lower()
        if self.fusion_center not in {"optical_carrier", "balanced_bottleneck"}:
            raise ValueError(f"Unsupported fusion_center={fusion_center}")

        self.native_dims = {"optical": 768, "msi": 512, "sar": 1280}
        if native_dims:
            for mod, value in native_dims.items():
                if mod in self.native_dims:
                    self.native_dims[mod] = int(value)
        token_native_dims = {"optical": 768, "msi": 512, "sar": 1280}
        # Keep enough O/MSI tokens to reduce early information loss; SAR stays
        # compact because the native 6x6 SAR signal is low-resolution/noisy.
        self.token_budget = {
            "optical": int(token_budget_optical or 36),
            "msi": int(token_budget_msi or 44),
            "sar": int(token_budget_sar or 9),
        }
        self.extra_token_budget = {
            "optical_mid": max(0, int(mid_token_budget_optical)),
            "msi_early": max(0, int(early_token_budget_msi)),
            "msi_mid": max(0, int(mid_token_budget_msi)),
            "sar_mid": max(0, int(mid_token_budget_sar)),
        }

        self.modality_embed = nn.Embedding(4, common_dim)
        self.scale_embed = nn.Embedding(5, common_dim)  # local/global/pairwise/early/mid
        nn.init.normal_(self.modality_embed.weight, std=0.02)
        nn.init.normal_(self.scale_embed.weight, std=0.02)
        self.early_token_scale_logit = nn.Parameter(_scale_logit(early_token_scale_init))
        self.mid_token_scale_logit = nn.Parameter(_scale_logit(mid_token_scale_init))

        self.token_proj = nn.ModuleDict({
            mod: ModalityTokenProjector(
                native_dim=self.native_dims[mod],
                common_dim=common_dim,
                token_budget=self.token_budget[mod],
                dropout=dropout,
                token_native_dim=token_native_dims[mod],
            )
            for mod in MODALITIES
        })
        self.extra_token_proj = nn.ModuleDict({
            "optical_mid_native": nn.Sequential(
                nn.LayerNorm(1024),
                nn.Linear(1024, common_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(common_dim, common_dim),
                nn.LayerNorm(common_dim),
            ),
            "msi_early_native": nn.Sequential(
                nn.LayerNorm(256),
                nn.Linear(256, common_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(common_dim, common_dim),
                nn.LayerNorm(common_dim),
            ),
            "msi_mid_native": nn.Sequential(
                nn.LayerNorm(256),
                nn.Linear(256, common_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(common_dim, common_dim),
                nn.LayerNorm(common_dim),
            ),
            "sar_mid_native": nn.Sequential(
                nn.LayerNorm(80),
                nn.Linear(80, common_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(common_dim, common_dim),
                nn.LayerNorm(common_dim),
            ),
        })
        self.msi_spectral_global_proj = ProjectionHead(512, common_dim, dropout=dropout)
        self.msi_decur_global_proj = ProjectionHead(512, common_dim, dropout=dropout)
        self.pairwise_tokens = PairwiseInteractionTokens(common_dim, dropout=dropout) if self.use_pairwise_interaction_tokens else None
        self.pairwise_gate = (
            ComplementarityPairwiseGate(
                common_dim,
                hidden=max(common_dim // 2, 128),
                dropout=dropout,
                min_scale=pairwise_gate_min_scale,
                max_scale=pairwise_gate_max_scale,
            )
            if self.use_pairwise_interaction_tokens and self.use_complementarity_pairwise_gate
            else None
        )
        self.aux_gate = EvidenceConditionedAuxGate(
            common_dim,
            hidden=max(common_dim // 2, 128),
            dropout=dropout,
            min_scale=pairwise_gate_min_scale,
            max_scale=pairwise_gate_max_scale,
            optical_bias=anchor_optical_bias,
            msi_bias=anchor_msi_bias,
            sar_bias=anchor_sar_bias,
            score_guidance_enabled=self.score_guidance_enabled,
            score_guidance_strength=self.score_guidance_strength,
        )
        self.blocks = nn.ModuleList([
            OpticalCarrierResidualBlock(common_dim, heads=num_heads, dropout=dropout)
            for _ in range(self.num_layers)
        ])
        self.balanced_queries = nn.Parameter(torch.randn(1, self.num_fusion_queries, common_dim) * 0.02)
        self.balanced_blocks = nn.ModuleList([
            BottleneckExchangeBlock(common_dim, heads=num_heads, dropout=dropout)
            for _ in range(self.num_layers)
        ])
        self.bottleneck_pool = AttentionPool(common_dim, dropout)
        self.source_pool = AttentionPool(common_dim, dropout)
        self.reliability_gate = ScoreGuidedReliabilityGate(
            common_dim,
            hidden=max(common_dim // 2, 128),
            dropout=dropout,
            optical_bias=anchor_optical_bias,
            msi_bias=anchor_msi_bias,
            sar_bias=anchor_sar_bias,
            temperature=moe_gate_temperature,
            score_guidance_enabled=self.score_guidance_enabled,
            score_guidance_strength=self.score_guidance_strength,
            score_guidance_floor=self.score_guidance_floor,
        )
        self.missing_completion = (
            ConditionalMissingCompletion(
                common_dim,
                hidden=max(common_dim, 256),
                dropout=dropout,
            )
            if self.use_missing_completion
            else None
        )
        self.mix_gate = nn.Sequential(
            nn.LayerNorm(common_dim * 3 + 3),
            nn.Linear(common_dim * 3 + 3, common_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(common_dim, 1),
        )
        self.alignment_adapter = nn.Sequential(
            nn.LayerNorm(common_dim),
            nn.Linear(common_dim, common_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(common_dim * 2, common_dim),
        )
        self.anchor_fusion_balanced = MaskConditionedAnchorResidualFusion(
            dim=common_dim,
            dropout=dropout,
            residual_init=anchor_residual_init,
            single_residual_max=single_residual_max,
            two_residual_max=two_residual_max,
            full_residual_max=full_residual_max,
            optical_bias=anchor_optical_bias,
            msi_bias=anchor_msi_bias,
            sar_bias=anchor_sar_bias,
        )
        self.output_fusion = OpticalAnchoredTokenFusion(
            common_dim,
            dropout=dropout,
            residual_init=anchor_residual_init,
            single_residual_max=single_residual_max,
            two_residual_max=two_residual_max,
            full_residual_max=full_residual_max,
        )
        self.branch_refine = nn.Sequential(
            nn.LayerNorm(common_dim * 3 + 3),
            nn.Linear(common_dim * 3 + 3, common_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(common_dim, common_dim),
        )
        self.out_ln = nn.LayerNorm(common_dim)

        self.geo_mlp = (
            EncoderGeoMLP(out_dim=common_dim, hidden_dim=128, dropout=dropout, output_mode="bias")
            if self.use_image_geo else None
        )
        self.geo_slot = nn.Parameter(torch.randn(1, 2, common_dim) * 0.02)
        self.no_geo_token = nn.Parameter(torch.randn(1, 1, common_dim) * 0.02)
        self.image_geo_fusion = (
            ImageGeoResidualFusion(
                feature_dim=common_dim,
                ggt_checkpoint_path=ggt_checkpoint_path,
                dropout=max(dropout, 0.10),
                freeze_auxiliary=True,
                fusion_mode=image_geo_fusion_mode,
            )
            if self.use_final_geo_fusion else None
        )
        self.geo_residual_scale = nn.Parameter(torch.tensor(-3.0))

        self.context_encoder = GGTTextGeoContextEncoder(
            ggt_checkpoint_path=ggt_checkpoint_path,
            clip_model_name=clip_model_name,
            output_dim=common_dim,
            local_files_only=local_files_only,
            tune_text=tune_text,
            tune_geo=tune_geo,
            prompt_style=prompt_style,
            text_context_mode=text_context_mode,
            taxonomy_weight=taxonomy_weight,
            description_weight=description_weight,
            use_context_geo=False,
        )
        self.logit_scale = nn.Parameter(torch.tensor(1.0 / 0.07).log())

        if self.use_missing_tokens:
            self.missing_global = nn.ParameterDict({
                mod: nn.Parameter(torch.randn(1, self.native_dims[mod]) * 0.02)
                for mod in MODALITIES
            })
            self.missing_tokens = nn.ParameterDict({
                mod: nn.Parameter(torch.randn(1, self.token_budget[mod], token_native_dims[mod]) * 0.02)
                for mod in MODALITIES
            })
        else:
            self.missing_global = None
            self.missing_tokens = None
        self.freeze_inactive_fusion_branch()

    def is_inactive_fusion_parameter(self, name: str) -> bool:
        """Return True for parameters belonging only to the inactive route."""
        if self.fusion_center == "balanced_bottleneck":
            inactive_prefixes = (
                "aux_gate.",
                "blocks.",
                "output_fusion.",
                "branch_refine.",
            )
        else:
            inactive_prefixes = (
                "pairwise_gate.",
                "balanced_queries",
                "balanced_blocks.",
                "bottleneck_pool.",
                "source_pool.",
                "reliability_gate.",
                "missing_completion.",
                "mix_gate.",
                "alignment_adapter.",
                "anchor_fusion_balanced.",
            )
        return name.startswith(inactive_prefixes)

    def freeze_inactive_fusion_branch(self) -> Dict[str, int]:
        """Freeze unused fusion branch so the selected route is a clean ablation."""
        frozen = 0
        for name, param in self.named_parameters():
            if self.is_inactive_fusion_parameter(name):
                param.requires_grad_(False)
                frozen += param.numel()
        return {"frozen_inactive": frozen}

    def _build_grouped_bottleneck_mask(
        self,
        source_groups: torch.Tensor,
        source_mask: torch.Tensor,
        mod_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Additive attention mask for scheduler-style grouped bottleneck.

        Source groups: 0=optical, 1=MSI, 2=SAR, 3=shared/cross tokens.
        Dedicated queries see their own modality plus shared tokens; cross
        queries see every available token. Returned shape is [B * heads, Q, S].
        """
        B = mod_mask.size(0)
        Q = self.num_fusion_queries
        S = int(source_groups.numel())
        query_groups = torch.full((Q,), 3, device=source_groups.device, dtype=torch.long)
        cursor = 0
        for group_id, key in enumerate(("optical", "msi", "sar")):
            count = min(self.grouped_query_counts.get(key, 0), max(Q - cursor, 0))
            if count > 0:
                query_groups[cursor:cursor + count] = group_id
                cursor += count
        if cursor < Q:
            query_groups[cursor:] = 3

        src_groups = source_groups.to(device=mod_mask.device).view(1, 1, S)
        q_groups = query_groups.to(device=mod_mask.device).view(1, Q, 1)
        src_present = source_mask.to(device=mod_mask.device).view(B, 1, S).bool()
        allowed = src_present.expand(B, Q, S)
        for group_id in range(3):
            dedicated = q_groups == group_id
            available = mod_mask[:, group_id].view(B, 1, 1) > 0.5
            group_allowed = ((src_groups == group_id) | (src_groups == 3)).expand(B, Q, S) & src_present
            allowed = torch.where(dedicated & available, group_allowed, allowed)
        allowed = torch.where(allowed.any(dim=-1, keepdim=True), allowed, src_present.expand(B, Q, S))
        mask = torch.zeros(B, Q, S, device=mod_mask.device, dtype=torch.float32)
        mask = mask.masked_fill(~allowed, -1e4)
        return mask.repeat_interleave(self.num_heads, dim=0)

    def _query_group_ids(self, device: torch.device) -> torch.Tensor:
        query_groups = torch.full((self.num_fusion_queries,), 3, device=device, dtype=torch.long)
        cursor = 0
        for group_id, key in enumerate(("optical", "msi", "sar")):
            count = min(self.grouped_query_counts.get(key, 0), max(self.num_fusion_queries - cursor, 0))
            if count > 0:
                query_groups[cursor:cursor + count] = group_id
                cursor += count
        return query_groups

    def _pool_grouped_bottleneck(
        self,
        bottleneck: torch.Tensor,
        mod_mask: torch.Tensor,
        branch_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Pool grouped queries with optional sample-level reliability weights."""
        B, Q, _ = bottleneck.shape
        query_groups = self._query_group_ids(bottleneck.device)
        weights = torch.ones(B, Q, device=bottleneck.device, dtype=bottleneck.dtype)
        for group_id in range(3):
            group_query = (query_groups == group_id).view(1, Q)
            if group_query.any():
                valid = mod_mask[:, group_id:group_id + 1].to(dtype=bottleneck.dtype)
                weights = torch.where(group_query, valid.expand(B, Q), weights)
        cross_query = (query_groups == 3).view(1, Q)
        if cross_query.any():
            cross_valid = (mod_mask.sum(dim=1, keepdim=True) > 0).to(dtype=bottleneck.dtype)
            weights = torch.where(cross_query, cross_valid.expand(B, Q), weights)
        base_prob = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)

        strength = self.score_guided_pool_strength if branch_weights is not None else 0.0
        if strength > 0.0 and branch_weights is not None:
            guided = torch.zeros_like(base_prob)
            branch = branch_weights.to(device=bottleneck.device, dtype=bottleneck.dtype) * mod_mask.to(dtype=bottleneck.dtype)
            branch = branch / branch.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            cross_mask = (query_groups == 3).view(1, Q)
            cross_count = int(cross_mask.sum().item())
            cross_mass = 0.0
            if cross_count > 0:
                # Keep cross-modal queries as the interaction bus; score guidance
                # only redistributes the dedicated O/M/S groups.
                cross_mass = min(0.35, max(0.15, cross_count / max(float(Q), 1.0)))
                cross_valid = (mod_mask.sum(dim=1, keepdim=True) > 0).to(dtype=bottleneck.dtype)
                guided = torch.where(
                    cross_mask,
                    cross_valid.expand(B, Q) * (cross_mass / max(cross_count, 1)),
                    guided,
                )
            dedicated_mass = 1.0 - cross_mass
            for group_id in range(3):
                group_mask = (query_groups == group_id).view(1, Q)
                count = int(group_mask.sum().item())
                if count <= 0:
                    continue
                mass = dedicated_mass * branch[:, group_id:group_id + 1]
                guided = torch.where(group_mask, mass.expand(B, Q) / count, guided)
            guided = guided * (weights > 0).to(dtype=guided.dtype)
            guided = guided / guided.sum(dim=1, keepdim=True).clamp_min(1e-6)
            prob = (1.0 - strength) * base_prob + strength * guided
            prob = prob / prob.sum(dim=1, keepdim=True).clamp_min(1e-6)
        else:
            prob = base_prob
        return (bottleneck * prob.unsqueeze(-1)).sum(dim=1)

    def _pool_grouped_bottleneck_parts(
        self,
        bottleneck: torch.Tensor,
        mod_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pool Optical, MSI, SAR, and cross-modal query groups for auxiliary supervision."""
        B, Q, D = bottleneck.shape
        cursor = 0
        features: List[torch.Tensor] = []
        masks: List[torch.Tensor] = []
        zero = bottleneck.new_zeros(B, D)
        for group_id, key in enumerate(("optical", "msi", "sar")):
            count = min(self.grouped_query_counts.get(key, 0), max(Q - cursor, 0))
            if count > 0:
                pooled = bottleneck[:, cursor:cursor + count].mean(dim=1)
                cursor += count
            else:
                pooled = zero
            valid = mod_mask[:, group_id].to(dtype=bottleneck.dtype)
            features.append(pooled * valid.unsqueeze(-1))
            masks.append(valid)

        if cursor < Q:
            cross = bottleneck[:, cursor:].mean(dim=1)
        else:
            cross = bottleneck.mean(dim=1)
        cross_valid = (mod_mask.sum(dim=1) > 0).to(dtype=bottleneck.dtype)
        features.append(cross * cross_valid.unsqueeze(-1))
        masks.append(cross_valid)
        return torch.stack(features, dim=1), torch.stack(masks, dim=1)

    def _apply_missing_modality(
        self,
        feat: Mapping[str, torch.Tensor],
        modality: str,
        mask: torch.Tensor,
        batch_size: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        global_feat = feat.get("global_feature")
        tokens = feat.get("tokens")
        global_dim = global_feat.size(-1) if global_feat is not None else self.native_dims.get(modality, 512)
        token_dim = tokens.size(-1) if tokens is not None else self.native_dims.get(modality, 512)
        token_len = tokens.size(1) if tokens is not None else self.token_budget[modality]

        if self.missing_global is not None and modality in self.missing_global:
            missing_g = self.missing_global[modality].expand(batch_size, -1).to(mask.device)
            if missing_g.size(-1) != global_dim:
                missing_g = torch.zeros(batch_size, global_dim, device=mask.device)
        else:
            missing_g = torch.zeros(batch_size, global_dim, device=mask.device)
        if global_feat is None:
            global_feat = missing_g
        else:
            present = mask.unsqueeze(-1).to(global_feat.dtype)
            global_feat = present * global_feat + (1.0 - present) * missing_g.to(global_feat.dtype)

        if self.missing_tokens is not None and modality in self.missing_tokens:
            missing_t = self.missing_tokens[modality]
            if missing_t.size(-1) != token_dim or missing_t.size(1) != token_len:
                missing_t = torch.zeros(1, token_len, token_dim, device=mask.device)
            missing_t = missing_t.expand(batch_size, -1, -1).to(mask.device)
        else:
            missing_t = torch.zeros(batch_size, token_len, token_dim, device=mask.device)
        if tokens is None:
            tokens = missing_t
        else:
            missing_t = missing_t.to(dtype=tokens.dtype)
            present = mask.view(-1, 1, 1).to(tokens.dtype)
            tokens = present * tokens + (1.0 - present) * missing_t
        return global_feat, tokens

    @staticmethod
    def _limit_tokens(tokens: torch.Tensor, budget: int) -> torch.Tensor:
        """Keep a deterministic, evenly sampled subset of native tokens within the token budget."""
        budget = int(budget)
        if budget <= 0 or tokens.size(1) <= budget:
            return tokens
        idx = torch.linspace(
            0,
            tokens.size(1) - 1,
            steps=budget,
            device=tokens.device,
        ).round().long()
        return tokens.index_select(1, idx)

    def _project_extra_tokens(
        self,
        feat: Mapping[str, torch.Tensor],
        modality: str,
        key: str,
        budget_key: str,
        mask: torch.Tensor,
        level_id: int,
        modality_id: int,
        scale: torch.Tensor,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        if not self.use_multilevel_tokens:
            return None
        native_key = f"{key}_native"
        tokens = feat.get(native_key)
        native_proj_key = f"{budget_key}_native"
        native_projector = self.extra_token_proj[native_proj_key] if native_proj_key in self.extra_token_proj else None
        use_native = isinstance(tokens, torch.Tensor) and native_projector is not None
        if not use_native:
            tokens = feat.get(key)
        if not isinstance(tokens, torch.Tensor) or tokens.numel() == 0:
            return None
        budget = self.extra_token_budget.get(budget_key, 0)
        if budget <= 0:
            return None
        tokens = self._limit_tokens(tokens, budget)
        if use_native:
            expected_dim = native_projector[0].normalized_shape[0] if isinstance(native_projector[0], nn.LayerNorm) else tokens.size(-1)
            if tokens.size(-1) != expected_dim:
                tokens = feat.get(key)
                if not isinstance(tokens, torch.Tensor) or tokens.numel() == 0:
                    return None
                tokens = self._limit_tokens(tokens, budget)
                use_native = False
        if use_native:
            projected = native_projector(tokens)
        else:
            projected = self.token_proj[modality].proj(tokens)
        present = mask.view(-1, 1, 1).to(dtype=projected.dtype, device=projected.device)
        projected = projected * present
        projected = projected * scale.to(device=projected.device, dtype=projected.dtype)
        projected = (
            projected
            + self.modality_embed(torch.tensor(modality_id, device=device)).view(1, 1, -1)
            + self.scale_embed(torch.tensor(level_id, device=device)).view(1, 1, -1)
        )
        return projected * present

    def _collect_multilevel_tokens(
        self,
        opt_feat: Mapping[str, torch.Tensor],
        msi_feat: Mapping[str, torch.Tensor],
        sar_feat: Mapping[str, torch.Tensor],
        mod_mask: torch.Tensor,
        device: torch.device,
    ) -> Dict[str, List[torch.Tensor]]:
        if not self.use_multilevel_tokens:
            return {"all": [], "optical": [], "msi": [], "sar": []}
        early_scale = torch.sigmoid(self.early_token_scale_logit)
        mid_scale = torch.sigmoid(self.mid_token_scale_logit)
        specs = [
            (opt_feat, "optical", "mid_tokens", "optical_mid", 0, 4, mid_scale),
            (msi_feat, "msi", "early_tokens", "msi_early", 1, 3, early_scale),
            (msi_feat, "msi", "mid_tokens", "msi_mid", 1, 4, mid_scale),
            (sar_feat, "sar", "mid_tokens", "sar_mid", 2, 4, mid_scale),
        ]
        tokens_by_mod: Dict[str, List[torch.Tensor]] = {"all": [], "optical": [], "msi": [], "sar": []}
        for feat, modality, key, budget_key, modality_id, level_id, scale in specs:
            part = self._project_extra_tokens(
                feat,
                modality,
                key,
                budget_key,
                mod_mask[:, modality_id],
                level_id,
                modality_id,
                scale,
                device,
            )
            if part is not None:
                tokens_by_mod["all"].append(part)
                tokens_by_mod[modality].append(part)
        return tokens_by_mod

    def _geo_feature(
        self,
        geo: Optional[torch.Tensor],
        geo_mask: Optional[torch.Tensor],
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if self.geo_mlp is not None and geo is not None:
            (geo_bias,) = self.geo_mlp(geo, geo_mask)
            return geo_bias.to(dtype=dtype)
        return self.no_geo_token.expand(batch_size, -1, -1).squeeze(1).to(device=device, dtype=dtype)

    def _encode_image_balanced(
        self,
        *,
        o_proj: torch.Tensor,
        m_proj: torch.Tensor,
        s_proj: torch.Tensor,
        o_global_proj: torch.Tensor,
        m_global_proj: torch.Tensor,
        s_global_proj: torch.Tensor,
        multilevel_tokens: Optional[List[torch.Tensor]],
        multilevel_tokens_by_mod: Optional[Mapping[str, List[torch.Tensor]]],
        msi_feat: Mapping[str, torch.Tensor],
        geo_feat: torch.Tensor,
        mod_mask: torch.Tensor,
        score_prior: Optional[torch.Tensor],
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        B = o_proj.size(0)
        dtype = o_global_proj.dtype
        if self.missing_completion is not None:
            o_global_proj, m_global_proj, s_global_proj, completion_gate = self.missing_completion(
                o_global_proj,
                m_global_proj,
                s_global_proj,
                mod_mask,
            )
        else:
            completion_gate = torch.zeros(B, 3, device=device, dtype=dtype)

        global_tokens: List[torch.Tensor] = []
        if self.use_global_summary_tokens:
            global_mask = mod_mask.view(B, 3, 1).to(dtype=dtype)
            global_tokens.append(
                (
                    torch.stack([o_global_proj, m_global_proj, s_global_proj], dim=1)
                    + self.scale_embed(torch.tensor(1, device=device)).view(1, 1, -1)
                )
                * global_mask
            )

        pairwise_gate_weights = None
        pairwise_gate_aux = torch.zeros((), device=device, dtype=dtype)
        pair_tokens: List[torch.Tensor] = []
        if self.pairwise_tokens is not None:
            pair = self.pairwise_tokens(o_global_proj, m_global_proj, s_global_proj, mod_mask)
            if self.pairwise_gate is not None:
                pairwise_gate_weights, pairwise_gate_aux = self.pairwise_gate(
                    o_global_proj,
                    m_global_proj,
                    s_global_proj,
                    mod_mask,
                )
                pair = pair * pairwise_gate_weights.unsqueeze(-1).to(dtype=pair.dtype)
            pair_mask = torch.stack(
                [
                    mod_mask[:, 0] * mod_mask[:, 1],
                    mod_mask[:, 0] * mod_mask[:, 2],
                    mod_mask[:, 1] * mod_mask[:, 2],
                ],
                dim=1,
            ).view(B, 3, 1).to(dtype=pair.dtype)
            pair_tokens.append((pair + self.scale_embed(torch.tensor(2, device=device)).view(1, 1, -1)) * pair_mask)

        extra_tokens: List[torch.Tensor] = []
        m_spectral_g = msi_feat.get("spectral_feature")
        m_decur_g = msi_feat.get("decur_feature")
        if m_spectral_g is not None:
            ms = self.msi_spectral_global_proj(mod_mask[:, 1:2] * m_spectral_g).unsqueeze(1)
            extra_tokens.append(
                (ms + self.modality_embed(torch.tensor(1, device=device)).view(1, 1, -1))
                * mod_mask[:, 1:2].view(B, 1, 1)
            )
        if m_decur_g is not None:
            md = self.msi_decur_global_proj(mod_mask[:, 1:2] * m_decur_g).unsqueeze(1)
            extra_tokens.append(
                (md + self.modality_embed(torch.tensor(1, device=device)).view(1, 1, -1))
                * mod_mask[:, 1:2].view(B, 1, 1)
            )

        geo_tokens: List[torch.Tensor] = []
        if self.use_geo_tokens:
            geo_tokens.append(
                self.geo_slot.expand(B, -1, -1).to(dtype=geo_feat.dtype)
                + geo_feat.unsqueeze(1)
                + self.modality_embed(torch.tensor(3, device=device)).view(1, 1, -1)
                + self.scale_embed(torch.tensor(1, device=device)).view(1, 1, -1)
            )

        multilevel_tokens = multilevel_tokens or []
        multilevel_tokens_by_mod = multilevel_tokens_by_mod or {}
        source_parts: List[torch.Tensor] = [o_proj, m_proj, s_proj]
        source_groups = [
            torch.full((o_proj.size(1),), 0, device=device, dtype=torch.long),
            torch.full((m_proj.size(1),), 1, device=device, dtype=torch.long),
            torch.full((s_proj.size(1),), 2, device=device, dtype=torch.long),
        ]
        source_masks = [
            mod_mask[:, 0:1].expand(B, o_proj.size(1)),
            mod_mask[:, 1:2].expand(B, m_proj.size(1)),
            mod_mask[:, 2:3].expand(B, s_proj.size(1)),
        ]
        assigned_multilevel_ids = set()
        for group_id, key in enumerate(("optical", "msi", "sar")):
            for part in multilevel_tokens_by_mod.get(key, []):
                assigned_multilevel_ids.add(id(part))
                source_parts.append(part)
                source_groups.append(torch.full((part.size(1),), group_id, device=device, dtype=torch.long))
                source_masks.append((part.detach().abs().sum(dim=-1) > 0).to(dtype=mod_mask.dtype))
        for part in multilevel_tokens:
            if id(part) in assigned_multilevel_ids:
                continue
            source_parts.append(part)
            source_groups.append(torch.full((part.size(1),), 3, device=device, dtype=torch.long))
            source_masks.append((part.detach().abs().sum(dim=-1) > 0).to(dtype=mod_mask.dtype))
        for part in extra_tokens:
            source_parts.append(part)
            source_groups.append(torch.full((part.size(1),), 1, device=device, dtype=torch.long))
            source_masks.append((part.detach().abs().sum(dim=-1) > 0).to(dtype=mod_mask.dtype))
        for part in global_tokens + pair_tokens + geo_tokens:
            source_parts.append(part)
            source_groups.append(torch.full((part.size(1),), 3, device=device, dtype=torch.long))
            source_masks.append((part.detach().abs().sum(dim=-1) > 0).to(dtype=mod_mask.dtype))
        source = torch.cat(source_parts, dim=1)
        source_group_ids = torch.cat(source_groups, dim=0)
        source_mask = torch.cat(source_masks, dim=1).clamp(0.0, 1.0)
        bottleneck = self.balanced_queries.expand(B, -1, -1)
        grouped_attn_mask = (
            self._build_grouped_bottleneck_mask(source_group_ids, source_mask, mod_mask)
            if self.use_grouped_bottleneck else None
        )
        for block in self.balanced_blocks:
            bottleneck, source = block(bottleneck, source, grouped_attn_mask)

        rel_weights, reliability_aux = self.reliability_gate(
            o_global_proj,
            m_global_proj,
            s_global_proj,
            mod_mask,
            score_prior=score_prior,
        )
        bottleneck_global = (
            self._pool_grouped_bottleneck(bottleneck, mod_mask, rel_weights)
            if self.use_grouped_bottleneck else self.bottleneck_pool(bottleneck)
        )
        if self.use_grouped_bottleneck:
            group_query_features, group_query_mask = self._pool_grouped_bottleneck_parts(bottleneck, mod_mask)
        else:
            group_query_features = bottleneck.new_zeros(B, 4, bottleneck.size(-1))
            group_query_mask = bottleneck.new_zeros(B, 4)
        source_global = self.source_pool(source)
        branch_stack = torch.stack([o_global_proj, m_global_proj, s_global_proj], dim=1)
        branch_global = (rel_weights.unsqueeze(-1) * branch_stack).sum(dim=1)

        if self.use_mix_gate:
            mix_in = torch.cat([branch_global, bottleneck_global, source_global, mod_mask.to(dtype=source_global.dtype)], dim=-1)
            token_mix = torch.sigmoid(self.mix_gate(mix_in))
        else:
            token_mix = torch.full(
                (B, 1),
                self.fixed_bottleneck_mix,
                device=bottleneck_global.device,
                dtype=bottleneck_global.dtype,
            )
        fused_global = token_mix * bottleneck_global + (1.0 - token_mix) * branch_global
        fused_global, branch_weights, residual_gate = self.anchor_fusion_balanced(
            o_global_proj,
            m_global_proj,
            s_global_proj,
            fused_global,
            mod_mask,
            branch_weights=rel_weights,
        )
        if self.use_alignment_adapter and self.alignment_adapter_scale > 0.0:
            fused_global = fused_global + self.alignment_adapter_scale * torch.tanh(self.alignment_adapter(fused_global))
        fused_global = self.out_ln(fused_global)
        return {
            "fused_global": fused_global,
            "fused_tokens": bottleneck,
            "group_query_features": group_query_features,
            "group_query_mask": group_query_mask,
            "token_global": bottleneck_global,
            "source_global": source_global,
            "branch_weights": branch_weights,
            "rel_weights": rel_weights,
            "pairwise_gate_weights": pairwise_gate_weights,
            "completion_gate": completion_gate,
            "residual_gate": residual_gate,
            "moe_aux_loss": reliability_aux + pairwise_gate_aux,
            "reliability_aux_loss": reliability_aux,
            "pairwise_gate_aux_loss": pairwise_gate_aux,
        }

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
        B = opt_feat["global_feature"].shape[0]
        device = opt_feat["global_feature"].device
        dtype = opt_feat["global_feature"].dtype
        if modality_mask is None:
            modality_mask = torch.ones(B, 3, device=device, dtype=dtype)
        mod_mask = modality_mask.float().clamp(0.0, 1.0)

        o_global, o_tokens = self._apply_missing_modality(opt_feat, "optical", mod_mask[:, 0], B)
        m_global, m_tokens = self._apply_missing_modality(msi_feat, "msi", mod_mask[:, 1], B)
        s_global, s_tokens = self._apply_missing_modality(sar_feat, "sar", mod_mask[:, 2], B)

        o_proj, o_global_proj = self.token_proj["optical"](o_tokens, o_global)
        m_proj, m_global_proj = self.token_proj["msi"](m_tokens, m_global)
        s_proj, s_global_proj = self.token_proj["sar"](s_tokens, s_global)

        o_proj = o_proj + self.modality_embed(torch.tensor(0, device=device)).view(1, 1, -1)
        m_proj = m_proj + self.modality_embed(torch.tensor(1, device=device)).view(1, 1, -1)
        s_proj = s_proj + self.modality_embed(torch.tensor(2, device=device)).view(1, 1, -1)
        local_embed = self.scale_embed(torch.tensor(0, device=device)).view(1, 1, -1)
        global_embed = self.scale_embed(torch.tensor(1, device=device)).view(1, 1, -1)
        pair_embed = self.scale_embed(torch.tensor(2, device=device)).view(1, 1, -1)
        o_proj = o_proj + local_embed
        m_proj = m_proj + local_embed
        s_proj = s_proj + local_embed
        multilevel_tokens_by_mod = self._collect_multilevel_tokens(
            opt_feat,
            msi_feat,
            sar_feat,
            mod_mask,
            device,
        )
        multilevel_tokens = multilevel_tokens_by_mod["all"]

        extra_aux_tokens: List[torch.Tensor] = []
        m_spectral_g = msi_feat.get("spectral_feature")
        m_decur_g = msi_feat.get("decur_feature")
        if m_spectral_g is not None:
            ms = self.msi_spectral_global_proj(mod_mask[:, 1:2] * m_spectral_g).unsqueeze(1)
            extra_aux_tokens.append((ms + self.modality_embed(torch.tensor(1, device=device)).view(1, 1, -1) + global_embed) * mod_mask[:, 1:2].view(B, 1, 1))
        if m_decur_g is not None:
            md = self.msi_decur_global_proj(mod_mask[:, 1:2] * m_decur_g).unsqueeze(1)
            extra_aux_tokens.append((md + self.modality_embed(torch.tensor(1, device=device)).view(1, 1, -1) + global_embed) * mod_mask[:, 1:2].view(B, 1, 1))

        geo_feat = self._geo_feature(geo, geo_mask, B, device, o_global_proj.dtype)
        geo_tokens: List[torch.Tensor] = []
        if self.use_geo_tokens:
            geo_tokens.append(
                self.geo_slot.expand(B, -1, -1).to(dtype=geo_feat.dtype)
                + geo_feat.unsqueeze(1)
                + self.modality_embed(torch.tensor(3, device=device)).view(1, 1, -1)
                + global_embed
            )

        if self.fusion_center == "balanced_bottleneck":
            balanced = self._encode_image_balanced(
                o_proj=o_proj,
                m_proj=m_proj,
                s_proj=s_proj,
                o_global_proj=o_global_proj,
                m_global_proj=m_global_proj,
                s_global_proj=s_global_proj,
                multilevel_tokens=multilevel_tokens,
                multilevel_tokens_by_mod=multilevel_tokens_by_mod,
                msi_feat=msi_feat,
                geo_feat=geo_feat,
                mod_mask=mod_mask,
                score_prior=score_prior,
                device=device,
            )
            fused_global = balanced["fused_global"]
            carrier = balanced["fused_tokens"]
            token_global = balanced["token_global"]
            branch_anchor = balanced["source_global"]
            branch_weights = balanced["branch_weights"]
            pairwise_gate_weights = balanced["pairwise_gate_weights"]
            group_query_features = balanced["group_query_features"]
            group_query_mask = balanced["group_query_mask"]
            completion_gate = balanced["completion_gate"]
            residual_gate = balanced["residual_gate"]
            moe_aux_loss = balanced["moe_aux_loss"]
            reliability_aux_loss = balanced["reliability_aux_loss"]
            pairwise_gate_aux_loss = balanced["pairwise_gate_aux_loss"]
            rel_weights = balanced["rel_weights"]
        else:
            pairwise_gate_weights, branch_weights = self.aux_gate(
                o_global_proj,
                m_global_proj,
                s_global_proj,
                mod_mask,
                score_prior=score_prior,
            )
            pair = None
            if self.pairwise_tokens is not None:
                pair = self.pairwise_tokens(o_global_proj, m_global_proj, s_global_proj, mod_mask) + pair_embed
                if self.use_complementarity_pairwise_gate:
                    pair = pair * pairwise_gate_weights.unsqueeze(-1).to(dtype=pair.dtype)
                pair_mask = torch.stack(
                    [
                        mod_mask[:, 0] * mod_mask[:, 1],
                        mod_mask[:, 0] * mod_mask[:, 2],
                        mod_mask[:, 1] * mod_mask[:, 2],
                    ],
                    dim=1,
                ).view(B, 3, 1).to(dtype=pair.dtype)
                pair = pair * pair_mask
            # Keep optical as carrier. Auxiliary tokens remain accessible but never
            # become the main compressed representation.
            optical_extra = multilevel_tokens_by_mod["optical"]
            carrier = torch.cat([o_proj] + optical_extra, dim=1) if optical_extra else o_proj
            non_optical_extra = multilevel_tokens_by_mod["msi"] + multilevel_tokens_by_mod["sar"]
            m_aux = torch.cat([m_proj] + non_optical_extra + extra_aux_tokens + geo_tokens, dim=1) if (non_optical_extra or extra_aux_tokens or geo_tokens) else m_proj
            s_aux = s_proj
            for block in self.blocks:
                carrier = block(carrier, m_aux, s_aux, pair, pairwise_gate_weights)

            branch_stack = torch.stack([o_global_proj, m_global_proj, s_global_proj], dim=1)
            branch_anchor = (branch_weights.unsqueeze(-1) * branch_stack).sum(dim=1)
            branch_refine_in = torch.cat([o_global_proj, branch_anchor, geo_feat, mod_mask.to(dtype=o_global_proj.dtype)], dim=-1)
            branch_anchor = branch_anchor + 0.10 * torch.tanh(self.branch_refine(branch_refine_in))

            fused_global, token_global, residual_gate = self.output_fusion(
                carrier,
                o_global_proj,
                branch_anchor,
                mod_mask,
            )
            fused_global = self.out_ln(fused_global)
            completion_gate = torch.zeros(B, 3, device=device, dtype=o_global_proj.dtype)
            group_query_features = fused_global.new_zeros(B, 4, fused_global.size(-1))
            group_query_mask = fused_global.new_zeros(B, 4)
            moe_aux_loss = None
            reliability_aux_loss = None
            pairwise_gate_aux_loss = None
            rel_weights = branch_weights
        if self.optical_output_skip > 0.0 and mod_mask[:, 0].max() > 0:
            skip = mod_mask[:, 0:1].to(dtype=fused_global.dtype) * self.optical_output_skip
            fused_global = F.normalize(
                (1.0 - skip) * F.normalize(fused_global, dim=-1)
                + skip * F.normalize(o_global_proj, dim=-1),
                dim=-1,
            )
        pre_geo_fused_global = fused_global
        pre_geo_image_feature = F.normalize(_finite(pre_geo_fused_global), dim=-1)
        geo_fusion_weight = float(max(0.0, min(1.0, getattr(self, "geo_fusion_weight", 1.0))))
        if self.image_geo_fusion is not None and geo is not None and geo_fusion_weight > 0.0:
            geo_fused = self.image_geo_fusion(fused_global, geo, geo_mask)
            if getattr(self.image_geo_fusion, "fusion_mode", "") == "ggt_concat":
                # Stage-B calibration can ramp this from pure fused visual to
                # full GGT-style image-side geo. This avoids a hard jump from
                # Stage-A visual features into a geo-conditioned CLIP space.
                fused_global = (1.0 - geo_fusion_weight) * fused_global + geo_fusion_weight * geo_fused
            else:
                geo_scale = torch.sigmoid(self.geo_residual_scale) * self.geo_residual_scale_max
                fused_global = fused_global + geo_fusion_weight * geo_scale * (geo_fused - fused_global)

        image_feature = F.normalize(_finite(fused_global), dim=-1)
        return {
            "image_feature": image_feature,
            "pre_geo_image_feature": pre_geo_image_feature,
            "fused_tokens": carrier,
            "fused_global_raw": fused_global,
            "pre_geo_fused_global_raw": pre_geo_fused_global,
            "token_global_raw": token_global,
            "source_global_raw": branch_anchor,
            "group_query_features": group_query_features,
            "group_query_mask": group_query_mask,
            "optical_global": o_global_proj,
            "msi_global": m_global_proj,
            "sar_global": s_global_proj,
            "geo_global": geo_feat,
            "branch_weights": branch_weights,
            "reliability_weights": rel_weights,
            "score_prior": score_prior if score_prior is not None else torch.zeros_like(branch_weights),
            "pairwise_gate_weights": pairwise_gate_weights,
            "completion_gate": completion_gate,
            "anchor_residual_gate": residual_gate,
            "gate_mean": branch_weights,
            "moe_aux_loss": moe_aux_loss if isinstance(moe_aux_loss, torch.Tensor) else image_feature.new_tensor(0.0),
            "reliability_aux_loss": reliability_aux_loss if isinstance(reliability_aux_loss, torch.Tensor) else image_feature.new_tensor(0.0),
            "pairwise_gate_aux_loss": pairwise_gate_aux_loss if isinstance(pairwise_gate_aux_loss, torch.Tensor) else image_feature.new_tensor(0.0),
            "modality_mask": modality_mask,
            "diagnostics": {
                "fusion_variant": "ocmrf_v25",
                "fusion_center": self.fusion_center,
                "token_budget": dict(self.token_budget),
                "extra_token_budget": dict(self.extra_token_budget),
                "use_multilevel_tokens": self.use_multilevel_tokens,
                "early_token_scale": float(torch.sigmoid(self.early_token_scale_logit).detach().cpu()),
                "mid_token_scale": float(torch.sigmoid(self.mid_token_scale_logit).detach().cpu()),
                "num_optical_carrier_tokens": self.token_budget["optical"],
                "num_layers": self.num_layers,
                "use_geo_tokens": self.use_geo_tokens,
                "use_final_geo_fusion": self.use_final_geo_fusion,
                "geo_fusion_weight": geo_fusion_weight,
                "geo_residual_scale_max": self.geo_residual_scale_max,
                "use_pairwise_interaction_tokens": self.use_pairwise_interaction_tokens,
                "use_complementarity_pairwise_gate": self.use_complementarity_pairwise_gate,
                "use_missing_tokens": self.use_missing_tokens,
                "use_missing_completion": self.use_missing_completion,
                "optical_output_skip": self.optical_output_skip,
                "use_grouped_bottleneck": self.use_grouped_bottleneck,
                "grouped_query_counts": dict(self.grouped_query_counts),
                "use_mix_gate": self.use_mix_gate,
                "fixed_bottleneck_mix": self.fixed_bottleneck_mix,
                "use_alignment_adapter": self.use_alignment_adapter,
                "alignment_adapter_scale": self.alignment_adapter_scale,
                "score_guidance_enabled": self.score_guidance_enabled,
                "score_guidance_strength": self.score_guidance_strength,
                "score_guidance_floor": self.score_guidance_floor,
                "score_guided_pool_strength": self.score_guided_pool_strength,
            },
        }

    def encode_context(self, text_data: List[Dict[str, str]], aux_data: object, aux_mask: Optional[torch.Tensor]) -> torch.Tensor:
        return self.context_encoder(text_data, aux_data, aux_mask)["context_feature"]

    def forward(
        self,
        opt_feat: Mapping[str, torch.Tensor],
        msi_feat: Mapping[str, torch.Tensor],
        sar_feat: Mapping[str, torch.Tensor],
        text_data: List[Dict[str, str]],
        aux_data: object,
        aux_mask: Optional[torch.Tensor],
        geo: Optional[torch.Tensor] = None,
        geo_mask: Optional[torch.Tensor] = None,
        modality_mask: Optional[torch.Tensor] = None,
        score_prior: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        image = self.encode_image(
            opt_feat,
            msi_feat,
            sar_feat,
            geo=geo,
            geo_mask=geo_mask,
            modality_mask=modality_mask,
            score_prior=score_prior,
        )
        image["context_feature"] = self.encode_context(text_data, aux_data, aux_mask)
        image["logit_scale"] = self.logit_scale.exp().clamp(1.0, 100.0)
        return image

    def train(self, mode: bool = True):
        super().train(mode)
        if not any(p.requires_grad for p in self.context_encoder.parameters()):
            self.context_encoder.eval()
        if self.image_geo_fusion is not None and not any(p.requires_grad for p in self.image_geo_fusion.parameters()):
            self.image_geo_fusion.eval()
        return self

    def parameter_breakdown(self) -> Dict[str, Dict[str, float]]:
        def _count(mod):
            if mod is None:
                return 0, 0
            total = sum(p.numel() for p in mod.parameters())
            trainable = sum(p.numel() for p in mod.parameters() if p.requires_grad)
            return total, trainable

        modules = {
            "token_proj": self.token_proj,
            "extra_token_proj": self.extra_token_proj,
            "msi_extra_proj": nn.ModuleList([self.msi_spectral_global_proj, self.msi_decur_global_proj]),
            "aux_gate": self.aux_gate,
            "pairwise_tokens": self.pairwise_tokens,
            "pairwise_gate": self.pairwise_gate,
            "carrier_blocks": self.blocks,
            "balanced_blocks": self.balanced_blocks,
            "reliability_gate": self.reliability_gate,
            "missing_completion": self.missing_completion,
            "alignment_adapter": self.alignment_adapter,
            "anchor_fusion_balanced": self.anchor_fusion_balanced,
            "output_fusion": self.output_fusion,
            "branch_refine": self.branch_refine,
            "geo_mlp": self.geo_mlp,
            "image_geo_fusion": self.image_geo_fusion,
            "context_encoder": self.context_encoder,
        }
        out: Dict[str, Dict[str, float]] = {}
        total_all = train_all = 0
        for name, module in modules.items():
            total, trainable = _count(module)
            total_all += total
            train_all += trainable
            out[name] = {
                "total": total,
                "trainable": trainable,
                "trainable_ratio": round(100.0 * trainable / max(total, 1), 4),
            }
        for name, param in [
            ("modality_embed", self.modality_embed.weight),
            ("scale_embed", self.scale_embed.weight),
            ("early_token_scale_logit", self.early_token_scale_logit),
            ("mid_token_scale_logit", self.mid_token_scale_logit),
            ("balanced_queries", self.balanced_queries),
            ("logit_scale", self.logit_scale),
        ]:
            total = param.numel()
            trainable = total if param.requires_grad else 0
            total_all += total
            train_all += trainable
            out[name] = {
                "total": total,
                "trainable": trainable,
                "trainable_ratio": round(100.0 * trainable / max(total, 1), 4),
            }
        out["total"] = {
            "total": total_all,
            "trainable": train_all,
            "trainable_ratio": round(100.0 * train_all / max(total_all, 1), 4),
        }
        return out
