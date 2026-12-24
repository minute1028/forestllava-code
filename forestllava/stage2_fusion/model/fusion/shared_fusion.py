"""Shared token and projection utilities for multimodal fusion models."""

from __future__ import annotations

import os
from typing import Dict, Mapping, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from forestllava.stage2_fusion.model.fusion.shared_context import ModalityProjector
from forestllava.common.model.hierarchy_heads import HierarchyHeads
from forestllava.stage3_semalign_geo.semalign.single_modal import (
    ImageGeoResidualFusion,
    MSISemanticLateInteraction,
    ProjectionHead,
)
from forestllava.common.model.class_prototype_bank import MODEL_LEVELS


MODALITIES = ("optical", "msi", "sar")
NATIVE_DIMS = {"optical": 768, "msi": 512, "sar": 1280}


def _finite(x: torch.Tensor, clamp: float = 8.0) -> torch.Tensor:
    return torch.nan_to_num(x, nan=0.0, posinf=clamp, neginf=-clamp).clamp(-clamp, clamp)


def sanitize_native_logits(
    logits: torch.Tensor,
    clamp: float = 100.0,
) -> torch.Tensor:
    """Make frozen SemCLIP retrieval logits safe for score-space fusion."""
    return torch.nan_to_num(
        logits.float(), nan=0.0, posinf=float(clamp), neginf=-float(clamp),
    ).clamp(-float(clamp), float(clamp))


def stack_native_logits(native_logits: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Stack formal SemCLIP retrieval logits as ``[B, 3, C]`` in O/M/S order."""
    missing = [mod for mod in MODALITIES if mod not in native_logits]
    if missing:
        raise KeyError(f"native_logits missing modalities: {missing}")
    return torch.stack([sanitize_native_logits(native_logits[mod]) for mod in MODALITIES], dim=1)


def normalize_modality_mask(
    modality_mask: Optional[torch.Tensor],
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return a valid ``[B, 3]`` availability mask for score-space fusion."""
    if modality_mask is None:
        return torch.ones(batch_size, len(MODALITIES), device=device, dtype=dtype)
    mask = modality_mask.to(device=device, dtype=dtype)
    if mask.dim() == 1:
        mask = mask.view(1, -1).expand(batch_size, -1)
    if mask.size(1) != len(MODALITIES):
        raise ValueError(f"modality_mask must have 3 columns, got {tuple(mask.shape)}")
    empty = mask.sum(dim=1, keepdim=True) <= 0
    if empty.any():
        mask = mask.clone()
        mask[empty.expand_as(mask)] = 0
        mask[empty.squeeze(1), 0] = 1
    return mask


def masked_softmax_weights(
    logits: torch.Tensor,
    modality_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Softmax over O/M/S with unavailable modalities forced to zero weight."""
    logits = torch.nan_to_num(
        logits.float(), nan=0.0, posinf=20.0, neginf=-20.0,
    ).clamp(-20.0, 20.0)
    mask = normalize_modality_mask(
        modality_mask, logits.size(0), logits.device, logits.dtype,
    )
    masked_logits = logits.masked_fill(mask <= 0, -1e4)
    weights = F.softmax(masked_logits, dim=-1) * mask
    return weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)


def masked_weighted_native_logits(
    native_logits: Mapping[str, torch.Tensor],
    weight_logits: torch.Tensor,
    modality_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fuse formal O/M/S class logits with masked normalized modality weights."""
    stacked = stack_native_logits(native_logits)
    if weight_logits.dim() == 1:
        weight_logits = weight_logits.view(1, -1).expand(stacked.size(0), -1)
    weights = masked_softmax_weights(weight_logits.to(stacked.device, stacked.dtype), modality_mask)
    scores = (stacked * weights.unsqueeze(-1)).sum(dim=1)
    return scores, weights


def normalized_prior_weights(
    prior: torch.Tensor,
    modality_mask: Optional[torch.Tensor],
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Normalize a fixed O/M/S prior under a modality availability mask."""
    mask = normalize_modality_mask(modality_mask, batch_size, device, dtype)
    p = prior.to(device=device, dtype=dtype).view(1, -1).expand(batch_size, -1)
    p = p.clamp_min(1e-6) * mask
    return p / p.sum(dim=-1, keepdim=True).clamp_min(1e-6)


def native_logit_reliability_features(
    native_logits: Mapping[str, torch.Tensor],
    modality_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Build differentiable reliability features from native modality logits.
    
    Returns a tensor with shape [B, 18] containing confidence, margin, entropy, score spread, modality availability, and cross-modality distribution agreement."""
    stacked = stack_native_logits(native_logits).float()  # [B, 3, C]
    bsz, _, num_classes = stacked.shape
    mask = normalize_modality_mask(
        modality_mask, bsz, stacked.device, stacked.dtype,
    )
    probs = F.softmax(stacked, dim=-1)
    top2 = stacked.topk(min(2, num_classes), dim=-1).values
    top1 = top2[:, :, 0]
    if top2.size(-1) > 1:
        margin = top2[:, :, 0] - top2[:, :, 1]
    else:
        margin = torch.zeros_like(top1)
    confidence = probs.max(dim=-1).values
    entropy = -(probs * (probs.clamp_min(1e-8)).log()).sum(dim=-1)
    entropy = entropy / max(float(torch.log(torch.tensor(float(num_classes))).item()), 1e-6)
    std = stacked.std(dim=-1)
    stats = torch.stack([
        confidence,
        torch.tanh(margin / 5.0),
        1.0 - entropy,
        torch.tanh(std / 5.0),
    ], dim=-1).flatten(1)  # [B, 12]
    agree_om = (probs[:, 0] * probs[:, 1]).sum(dim=-1, keepdim=True)
    agree_os = (probs[:, 0] * probs[:, 2]).sum(dim=-1, keepdim=True)
    agree_ms = (probs[:, 1] * probs[:, 2]).sum(dim=-1, keepdim=True)
    agreement = torch.cat([agree_om, agree_os, agree_ms], dim=-1)
    return torch.cat([stats, mask, agreement], dim=-1).to(
        device=stacked.device, dtype=stacked.dtype,
    )


def native_topk_candidate_support(
    native_logits: Mapping[str, torch.Tensor],
    modality_mask: Optional[torch.Tensor] = None,
    topk: int = 5,
) -> torch.Tensor:
    """Return unlabeled candidate support from native Optical, MSI, and SAR Top-K sets.
    
    The output has shape [B, C] and counts how many available modalities include each class in their Top-K set."""
    stacked = stack_native_logits(native_logits).float()  # [B, 3, C]
    bsz, _, num_classes = stacked.shape
    k = max(1, min(int(topk), num_classes))
    mask = normalize_modality_mask(
        modality_mask, bsz, stacked.device, stacked.dtype,
    )
    topk_idx = stacked.topk(k, dim=-1).indices
    topk_mask = torch.zeros_like(stacked)
    topk_mask.scatter_(2, topk_idx, 1.0)
    topk_mask = topk_mask * mask.unsqueeze(-1)
    denom = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    return topk_mask.sum(dim=1) / denom


def native_topk_overlap_features(
    native_logits: Mapping[str, torch.Tensor],
    modality_mask: Optional[torch.Tensor] = None,
    topk: int = 5,
) -> torch.Tensor:
    """Build Top-1 agreement and Top-K overlap features for reliability routing.
    
    The output has shape [B, 6], with three pairwise Top-1 agreement values and three pairwise Top-K overlap ratios."""
    stacked = stack_native_logits(native_logits).float()
    bsz, _, num_classes = stacked.shape
    k = max(1, min(int(topk), num_classes))
    mask = normalize_modality_mask(
        modality_mask, bsz, stacked.device, stacked.dtype,
    )
    top1 = stacked.argmax(dim=-1)  # [B, 3]
    topk_idx = stacked.topk(k, dim=-1).indices
    topk_mask = torch.zeros_like(stacked)
    topk_mask.scatter_(2, topk_idx, 1.0)

    pairs = [(0, 1), (0, 2), (1, 2)]
    top1_agree = []
    topk_overlap = []
    for a, b in pairs:
        pair_present = (mask[:, a] > 0) & (mask[:, b] > 0)
        agree = top1[:, a].eq(top1[:, b]).to(stacked.dtype)
        agree = agree * pair_present.to(stacked.dtype)
        inter = (topk_mask[:, a] * topk_mask[:, b]).sum(dim=-1)
        overlap = inter / float(k)
        overlap = overlap * pair_present.to(stacked.dtype)
        top1_agree.append(agree.unsqueeze(-1))
        topk_overlap.append(overlap.unsqueeze(-1))
    return torch.cat(top1_agree + topk_overlap, dim=-1).to(
        device=stacked.device, dtype=stacked.dtype,
    )


def load_semclip_projections(
    global_proj: nn.ModuleDict,
    pretrained_paths: Optional[Mapping[str, str]],
    freeze: bool = True,
    projection_name: str = "global_proj",
) -> Dict[str, int]:
    """Load image_projector weights from single-modal SemCLIP checkpoints into the fusion projections.
    
    Args:
        global_proj: A ModuleDict with one projection head per modality.
        pretrained_paths: Optional checkpoint paths indexed by modality.
        freeze: Whether to freeze the loaded projection heads.
    
    Returns:
        A mapping from modality to the number of loaded parameters."""
    if not pretrained_paths:
        return {}
    report: Dict[str, int] = {}
    for mod, ckpt_path in pretrained_paths.items():
        if mod not in global_proj or not ckpt_path:
            report[mod] = 0
            continue
        if not os.path.exists(ckpt_path):
            print(f"  [WARN] SemCLIP checkpoint not found for {mod}: {ckpt_path}")
            report[mod] = 0
            continue
        ckpt = torch.load(ckpt_path, map_location="cpu")
        state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        # SemCLIP checkpoint: image_projector.net.{0,1,4,5}
        # ProjectionHead:       net.{0,1,4,5} (LayerNorm, Linear, Linear, LayerNorm)
        proj_state = {}
        for key, value in state.items():
            if key.startswith("image_projector."):
                target_key = key.replace("image_projector.", "", 1)
                proj_state[target_key] = value
        if proj_state:
            msg = global_proj[mod].load_state_dict(proj_state, strict=False)
            loaded = len(proj_state) - len(msg.unexpected_keys)
            report[mod] = loaded
            print(f"  [SemCLIP] {mod}/{projection_name}: loaded {loaded} projector params"
                  f" (missing={len(msg.missing_keys)})")
            if freeze:
                for p in global_proj[mod].parameters():
                    p.requires_grad_(False)
                print(f"  [SemCLIP] {mod}/{projection_name}: projection frozen"
                      " (preserves text alignment)")
        else:
            report[mod] = 0
            print(f"  [WARN] No image_projector keys found in {mod} checkpoint")
    return report


def load_semclip_context_reference(
    context_encoder: nn.Module,
    logit_scale: nn.Parameter,
    checkpoint_path: Optional[str],
    freeze_context: bool = True,
) -> Dict[str, int | str | bool]:
    """Load SemCLIP text/context tower and temperature for the fusion target space.

    V10 only loaded image projectors.  That left the fusion models training
    against a freshly initialized context LayerNorm/text-side state, which
    shifted the retrieval prototype space away from the formal single-modal
    SemCLIP evaluation.  Loading the optical SemCLIP context reference keeps
    image projectors, context prototypes, and training batches in one space.
    """
    report: Dict[str, int | str | bool] = {
        "checkpoint_path": checkpoint_path or "",
        "context_loaded": 0,
        "context_missing": 0,
        "context_unexpected": 0,
        "logit_scale_loaded": False,
    }
    if not checkpoint_path:
        return report
    if not os.path.exists(checkpoint_path):
        print(f"  [WARN] SemCLIP context checkpoint not found: {checkpoint_path}")
        return report

    ckpt = torch.load(checkpoint_path, map_location="cpu")
    state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    if not isinstance(state, dict):
        return report

    ctx_state = {}
    for key, value in state.items():
        if isinstance(value, torch.Tensor) and key.startswith("context_encoder."):
            ctx_state[key.replace("context_encoder.", "", 1)] = value
    if ctx_state:
        msg = context_encoder.load_state_dict(ctx_state, strict=False)
        loaded = len(ctx_state) - len(msg.unexpected_keys)
        report["context_loaded"] = loaded
        report["context_missing"] = len(msg.missing_keys)
        report["context_unexpected"] = len(msg.unexpected_keys)
        print(f"  [SemCLIP] context_encoder: loaded {loaded} params"
              f" (missing={len(msg.missing_keys)}, unexpected={len(msg.unexpected_keys)})")
        if freeze_context:
            for p in context_encoder.parameters():
                p.requires_grad_(False)
            print("  [SemCLIP] context_encoder: frozen (preserves prototype space)")
    else:
        print("  [WARN] No context_encoder keys found in SemCLIP checkpoint")

    scale = state.get("logit_scale")
    if isinstance(scale, torch.Tensor) and tuple(scale.shape) == tuple(logit_scale.shape):
        with torch.no_grad():
            logit_scale.copy_(scale)
        report["logit_scale_loaded"] = True
        if freeze_context:
            logit_scale.requires_grad_(False)
        print("  [SemCLIP] logit_scale: loaded"
              + (" and frozen" if freeze_context else ""))

    return report


def load_semclip_image_geo_reference(
    geo_residual_fusion: Optional[nn.Module],
    checkpoint_path: Optional[str],
    freeze_geo: bool = True,
) -> Dict[str, int | str]:
    """Load SemCLIP image-side 27Geo fusion into a fusion model if present."""
    report: Dict[str, int | str] = {
        "checkpoint_path": checkpoint_path or "",
        "image_geo_loaded": 0,
        "image_geo_missing": 0,
        "image_geo_unexpected": 0,
    }
    if geo_residual_fusion is None or not checkpoint_path:
        return report
    if not os.path.exists(checkpoint_path):
        print(f"  [WARN] SemCLIP image geo checkpoint not found: {checkpoint_path}")
        return report

    ckpt = torch.load(checkpoint_path, map_location="cpu")
    state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    if not isinstance(state, dict):
        return report

    geo_state = {}
    for key, value in state.items():
        if isinstance(value, torch.Tensor) and key.startswith("image_geo_fusion."):
            geo_state[key.replace("image_geo_fusion.", "", 1)] = value
    if geo_state:
        msg = geo_residual_fusion.load_state_dict(geo_state, strict=False)
        loaded = len(geo_state) - len(msg.unexpected_keys)
        report["image_geo_loaded"] = loaded
        report["image_geo_missing"] = len(msg.missing_keys)
        report["image_geo_unexpected"] = len(msg.unexpected_keys)
        print(f"  [SemCLIP] image_geo_fusion: loaded {loaded} params"
              f" (missing={len(msg.missing_keys)}, unexpected={len(msg.unexpected_keys)})")
        if freeze_geo:
            for p in geo_residual_fusion.parameters():
                p.requires_grad_(False)
            print("  [SemCLIP] image_geo_fusion: frozen (preserves optical identity)")
    else:
        print("  [WARN] No image_geo_fusion keys found in SemCLIP checkpoint")
    return report


def _load_checkpoint_state(checkpoint_path: Optional[str]) -> Dict[str, torch.Tensor]:
    if not checkpoint_path or not os.path.exists(checkpoint_path):
        return {}
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    return state if isinstance(state, dict) else {}


def _load_prefixed_module(
    module: nn.Module,
    state: Mapping[str, torch.Tensor],
    prefix: str,
) -> Dict[str, int]:
    own = module.state_dict()
    loadable = {}
    skipped = 0
    for key, value in state.items():
        if not isinstance(value, torch.Tensor) or not key.startswith(prefix):
            continue
        target = key.replace(prefix, "", 1)
        if target in own and tuple(own[target].shape) == tuple(value.shape):
            loadable[target] = value
        else:
            skipped += 1
    if loadable:
        msg = module.load_state_dict(loadable, strict=False)
        skipped += len(msg.missing_keys) + len(msg.unexpected_keys)
    return {"loaded": len(loadable), "skipped": skipped}


class FormalSemCLIPNativeBranches(nn.Module):
    """Reconstruct the image-side branches of the formal single-modal SemCLIP models for fusion training.
    
    This module returns native image embeddings and retrieval logits for Optical, MSI, and SAR using each modality’s trained path."""

    def __init__(
        self,
        common_dim: int,
        ggt_checkpoint_path: str,
        pretrained_paths: Optional[Mapping[str, str]],
        dropout: float = 0.05,
        image_geo_fusion_mode: str = "ggt_concat",
        freeze: bool = True,
    ) -> None:
        super().__init__()
        self.common_dim = int(common_dim)
        self.pretrained_paths = dict(pretrained_paths or {})
        self.image_geo_fusion = nn.ModuleDict({
            mod: ImageGeoResidualFusion(
                feature_dim=self.common_dim,
                ggt_checkpoint_path=ggt_checkpoint_path,
                dropout=max(float(dropout), 0.10),
                freeze_auxiliary=True,
                fusion_mode=image_geo_fusion_mode,
            )
            for mod in MODALITIES
        })

        self.msi_spectral_projector = ProjectionHead(
            self.common_dim, self.common_dim, dropout=dropout,
        )
        self.msi_decur_projector = ProjectionHead(
            self.common_dim, self.common_dim, dropout=dropout,
        )
        self.msi_late_interaction = MSISemanticLateInteraction(
            embed_dim=self.common_dim, dropout=dropout,
        )
        self.msi_broad_decur_weight = 0.42
        self.msi_broad_spectral_weight = 0.32
        self.msi_broad_late_weight = 0.26
        self.msi_broad_residual_scale_max = 0.30
        self.msi_broad_top1_bias = 0.018
        self.msi_broad_gate_temperature = 0.085
        init = 0.12 / self.msi_broad_residual_scale_max
        self.msi_broad_residual_scale_logit = nn.Parameter(
            torch.logit(torch.tensor(init))
        )

        self.load_report: Dict[str, Dict[str, int | str]] = {}
        self._image_geo_loaded = {mod: False for mod in MODALITIES}
        self._msi_spectral_loaded = False
        self._msi_decur_loaded = False
        self._msi_late_loaded = False
        self._load_references()
        if freeze:
            for p in self.parameters():
                p.requires_grad_(False)

    def _load_references(self) -> None:
        for mod, path in self.pretrained_paths.items():
            if mod not in MODALITIES:
                continue
            state = _load_checkpoint_state(path)
            report: Dict[str, int | str] = {"checkpoint_path": path or ""}
            if not state:
                report["missing_state"] = 1
                self.load_report[mod] = report
                continue

            geo_report = _load_prefixed_module(
                self.image_geo_fusion[mod], state, "image_geo_fusion.",
            )
            report["image_geo_loaded"] = geo_report["loaded"]
            report["image_geo_skipped"] = geo_report["skipped"]
            self._image_geo_loaded[mod] = geo_report["loaded"] > 0

            if mod == "msi":
                spec_report = _load_prefixed_module(
                    self.msi_spectral_projector, state, "msi_spectral_projector.",
                )
                decur_report = _load_prefixed_module(
                    self.msi_decur_projector, state, "msi_decur_projector.",
                )
                late_report = _load_prefixed_module(
                    self.msi_late_interaction, state, "msi_late_interaction.",
                )
                report["msi_spectral_projector_loaded"] = spec_report["loaded"]
                report["msi_decur_projector_loaded"] = decur_report["loaded"]
                report["msi_late_interaction_loaded"] = late_report["loaded"]
                self._msi_spectral_loaded = spec_report["loaded"] > 0
                self._msi_decur_loaded = decur_report["loaded"] > 0
                self._msi_late_loaded = late_report["loaded"] > 0
                scale = state.get("msi_broad_residual_scale_logit")
                if isinstance(scale, torch.Tensor) and tuple(scale.shape) == tuple(
                    self.msi_broad_residual_scale_logit.shape
                ):
                    with torch.no_grad():
                        self.msi_broad_residual_scale_logit.copy_(scale)
                    report["msi_broad_residual_scale_loaded"] = 1
            self.load_report[mod] = report

    @staticmethod
    def _apply_mask(z: torch.Tensor, modality_mask: Optional[torch.Tensor], index: int) -> torch.Tensor:
        if modality_mask is None:
            return z
        present = modality_mask[:, index:index + 1].to(device=z.device, dtype=z.dtype)
        return z * present

    def _image_geo(
        self,
        modality: str,
        image_feature: torch.Tensor,
        aux_data: Optional[torch.Tensor],
        aux_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if aux_data is None or not self._image_geo_loaded.get(modality, False):
            return image_feature
        return self.image_geo_fusion[modality](image_feature, aux_data, aux_mask)

    def encode(
        self,
        image_projectors: nn.ModuleDict,
        feats: Mapping[str, Mapping[str, torch.Tensor]],
        aux_data: Optional[torch.Tensor] = None,
        aux_mask: Optional[torch.Tensor] = None,
        modality_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Dict[str, object]]:
        outputs: Dict[str, Dict[str, torch.Tensor]] = {}
        features: Dict[str, torch.Tensor] = {}

        for idx, mod in enumerate(MODALITIES):
            feat = feats[mod]
            main = image_projectors[mod](feat["global_feature"])
            if mod != "msi":
                image = self._image_geo(mod, main, aux_data, aux_mask)
                image = F.normalize(_finite(image), dim=-1)
                image = self._apply_mask(image, modality_mask, idx)
                outputs[mod] = {"image_feature": image}
                features[mod] = image
                continue

            spectral_feature = feat.get("spectral_feature")
            decur_feature = feat.get("decur_feature")
            if not self._msi_spectral_loaded or not isinstance(spectral_feature, torch.Tensor):
                image = self._image_geo(mod, main, aux_data, aux_mask)
                image = F.normalize(_finite(image), dim=-1)
                image = self._apply_mask(image, modality_mask, idx)
                outputs[mod] = {"image_feature": image}
                features[mod] = image
                continue

            sharp = self.msi_spectral_projector(spectral_feature)
            main_geo = self._image_geo(mod, main, aux_data, aux_mask)
            sharp_geo = self._image_geo(mod, sharp, aux_data, aux_mask)
            image = F.normalize(_finite(sharp_geo), dim=-1)
            image = self._apply_mask(image, modality_mask, idx)

            out: Dict[str, torch.Tensor] = {
                "image_feature": image,
                "msi_main_image_feature": self._apply_mask(
                    F.normalize(_finite(main_geo), dim=-1), modality_mask, idx,
                ),
                "spectral_image_feature": image,
            }
            if (
                self._msi_decur_loaded
                and isinstance(decur_feature, torch.Tensor)
                and self.msi_broad_decur_weight > 0
            ):
                decur = self.msi_decur_projector(decur_feature)
                decur_geo = self._image_geo(mod, decur, aux_data, aux_mask)
                out["decur_image_feature"] = self._apply_mask(
                    F.normalize(_finite(decur_geo), dim=-1), modality_mask, idx,
                )
            tokens = feat.get("tokens")
            if isinstance(tokens, torch.Tensor):
                if modality_mask is not None:
                    present = modality_mask[:, idx:idx + 1].to(
                        device=tokens.device, dtype=tokens.dtype,
                    )
                    tokens = tokens * present.unsqueeze(1)
                out["msi_semantic_tokens"] = tokens

            outputs[mod] = out
            features[mod] = image

        return {"features": features, "outputs": outputs}

    @staticmethod
    def _top1_margin(logits: torch.Tensor) -> torch.Tensor:
        if logits.size(1) < 2:
            return logits.new_zeros(logits.size(0), 1)
        top2 = logits.topk(2, dim=1).values
        return (top2[:, :1] - top2[:, 1:2]).clamp_min(0.0)

    def _msi_logits(
        self,
        encoder_out: Mapping[str, torch.Tensor],
        prototypes: torch.Tensor,
    ) -> torch.Tensor:
        image_z = encoder_out.get("image_feature")
        if not isinstance(image_z, torch.Tensor):
            raise ValueError("MSI native output missing image_feature")
        proto = F.normalize(prototypes.to(device=image_z.device, dtype=image_z.dtype), dim=-1)
        sharp_logits = F.normalize(image_z, dim=-1) @ proto.t()

        terms = []
        weights = []
        decur_z = encoder_out.get("decur_image_feature")
        spectral_z = encoder_out.get("spectral_image_feature")
        if isinstance(decur_z, torch.Tensor) and self.msi_broad_decur_weight > 0:
            terms.append(F.normalize(decur_z, dim=-1) @ proto.t())
            weights.append(self.msi_broad_decur_weight)
        if isinstance(spectral_z, torch.Tensor) and self.msi_broad_spectral_weight > 0:
            terms.append(F.normalize(spectral_z, dim=-1) @ proto.t())
            weights.append(self.msi_broad_spectral_weight)
        tokens = encoder_out.get("msi_semantic_tokens")
        if (
            isinstance(tokens, torch.Tensor)
            and self._msi_late_loaded
            and self.msi_broad_late_weight > 0
            and self.msi_late_interaction is not None
        ):
            terms.append(self.msi_late_interaction(tokens, proto))
            weights.append(self.msi_broad_late_weight)
        if terms:
            w = sharp_logits.new_tensor(weights).view(-1, 1, 1)
            broad = (torch.stack(terms, dim=0) * w).sum(dim=0) / w.sum().clamp_min(1e-6)
        else:
            broad = sharp_logits

        residual = (broad - sharp_logits).clamp(-0.20, 0.20)
        residual_scale = self.msi_broad_residual_scale_max * torch.sigmoid(
            self.msi_broad_residual_scale_logit
        )
        confidence = self._top1_margin(sharp_logits)
        gate = torch.sigmoid(
            (self.msi_broad_gate_temperature - confidence)
            / self.msi_broad_gate_temperature
        )
        fused = sharp_logits + residual_scale * gate * residual
        if self.msi_broad_top1_bias > 0 and fused.size(1) > 0:
            top1 = sharp_logits.argmax(dim=1, keepdim=True)
            keep_score = sharp_logits.gather(1, top1) + self.msi_broad_top1_bias
            fused = fused.scatter(1, top1, torch.maximum(fused.gather(1, top1), keep_score))
        return fused

    def retrieval_logits(
        self,
        native_outputs: Mapping[str, Mapping[str, torch.Tensor]],
        prototypes: torch.Tensor,
        modality: Optional[str] = None,
    ) -> Dict[str, torch.Tensor] | torch.Tensor:
        proto = F.normalize(prototypes, dim=-1)

        def _one(mod: str) -> torch.Tensor:
            out = native_outputs.get(mod, {})
            if mod == "msi":
                return self._msi_logits(out, proto)
            image_z = out.get("image_feature")
            if not isinstance(image_z, torch.Tensor):
                raise ValueError(f"{mod} native output missing image_feature")
            return F.normalize(image_z, dim=-1) @ proto.to(
                device=image_z.device, dtype=image_z.dtype,
            ).t()

        if modality is not None:
            return _one(modality)
        return {mod: _one(mod) for mod in MODALITIES if mod in native_outputs}


class PerceiverSampler(nn.Module):
    """Compress local tokens to a fixed small budget."""

    def __init__(self, dim: int = 512, num_queries: int = 16, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.latents = nn.Parameter(torch.randn(1, num_queries, dim) * 0.02)
        self.q_ln = nn.LayerNorm(dim)
        self.kv_ln = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        q = self.latents.expand(tokens.size(0), -1, -1)
        q = q + self.attn(self.q_ln(q), self.kv_ln(tokens), self.kv_ln(tokens))[0]
        return _finite(q + self.ffn(q))


class BottleneckQueryFusion(nn.Module):
    """K learnable queries cross-attend to compact modality/context tokens."""

    def __init__(
        self,
        dim: int = 512,
        num_queries: int = 16,
        num_heads: int = 8,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, num_queries, dim) * 0.02)
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(nn.ModuleDict({
                "q_ln": nn.LayerNorm(dim),
                "kv_ln": nn.LayerNorm(dim),
                "cross": nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True),
                "self_ln": nn.LayerNorm(dim),
                "self": nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True),
                "ffn": nn.Sequential(
                    nn.LayerNorm(dim),
                    nn.Linear(dim, dim * 4),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(dim * 4, dim),
                ),
            }))
        self.pool = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )

    def forward(self, tokens: torch.Tensor, token_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        q = self.queries.expand(tokens.size(0), -1, -1)
        key_padding_mask = None if token_mask is None else ~token_mask
        for layer in self.layers:
            q = q + layer["cross"](
                layer["q_ln"](q),
                layer["kv_ln"](tokens),
                layer["kv_ln"](tokens),
                key_padding_mask=key_padding_mask,
            )[0]
            q = q + layer["self"](layer["self_ln"](q), layer["self_ln"](q), layer["self_ln"](q))[0]
            q = q + layer["ffn"](q)
        pooled = self.pool(torch.cat([q.mean(dim=1), q.max(dim=1).values], dim=-1))
        return _finite(q), _finite(pooled)


class FusionTokenUnifier(nn.Module):
    """Project global/local O-M-S features to compact common-dim tokens."""

    def __init__(
        self,
        dim: int = 512,
        optical_tokens: int = 24,
        msi_tokens: int = 36,
        sar_tokens: int = 9,
        dropout: float = 0.1,
        native_dims: Optional[Mapping[str, int]] = None,
    ):
        super().__init__()
        self.dim = dim
        self.native_dims = dict(NATIVE_DIMS)
        if native_dims:
            for mod, value in native_dims.items():
                if mod in MODALITIES:
                    self.native_dims[mod] = int(value)
        self.token_budget = {"optical": optical_tokens, "msi": msi_tokens, "sar": sar_tokens}
        self.global_proj = nn.ModuleDict({
            mod: ModalityProjector(self.native_dims[mod], dim, dropout) for mod in MODALITIES
        })
        self.token_proj = nn.ModuleDict({
            mod: ModalityProjector(self.native_dims[mod], dim, dropout) for mod in MODALITIES
        })
        self.samplers = nn.ModuleDict({
            "optical": PerceiverSampler(dim, optical_tokens, dropout=dropout),
            "msi": PerceiverSampler(dim, msi_tokens, dropout=dropout),
            "sar": PerceiverSampler(dim, sar_tokens, dropout=dropout),
        })
        self.modality_embed = nn.Embedding(3, dim)
        self.type_embed = nn.Embedding(4, dim)  # global/local/geo/prototype-memory
        self.avail_embed = nn.Embedding(2, dim)
        self.missing_global = nn.Parameter(torch.randn(3, 1, dim) * 0.02)
        self.dropout = nn.Dropout(dropout)

    def _add_embed(self, x: torch.Tensor, mod_idx: int, token_type: int, available: int) -> torch.Tensor:
        device = x.device
        return (
            x
            + self.modality_embed(torch.tensor(mod_idx, device=device))
            + self.type_embed(torch.tensor(token_type, device=device))
            + self.avail_embed(torch.tensor(available, device=device))
        )

    @staticmethod
    def _mask(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        while mask.dim() < x.dim():
            mask = mask.unsqueeze(-1)
        return x * mask.to(x.dtype)

    def forward(
        self,
        opt_feat: Mapping[str, torch.Tensor],
        msi_feat: Mapping[str, torch.Tensor],
        sar_feat: Mapping[str, torch.Tensor],
        modality_mask: torch.Tensor,
        use_local_tokens: bool = True,
        geo_tokens: Optional[torch.Tensor] = None,
        prototype_tokens: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        bsz = opt_feat["global_feature"].size(0)
        device = opt_feat["global_feature"].device
        feats = {"optical": opt_feat, "msi": msi_feat, "sar": sar_feat}
        tokens = []
        masks = []
        summaries: Dict[str, torch.Tensor] = {}
        for idx, mod in enumerate(MODALITIES):
            present = modality_mask[:, idx:idx + 1]
            g = self.global_proj[mod](feats[mod]["global_feature"])
            summaries[mod] = self._mask(g, present)
            g_tok = self._add_embed(g.unsqueeze(1), idx, 0, 1)
            missing = self._add_embed(self.missing_global[idx:idx + 1].expand(bsz, -1, -1), idx, 0, 0)
            g_tok = torch.where(present.view(bsz, 1, 1), g_tok, missing)
            tokens.append(g_tok)
            masks.append(torch.ones(bsz, 1, dtype=torch.bool, device=device))

            if use_local_tokens:
                raw = feats[mod].get("tokens")
                if raw is not None and torch.is_tensor(raw) and raw.size(1) > 0:
                    local = self.token_proj[mod](raw)
                    local = self.samplers[mod](local)
                else:
                    local = torch.zeros(bsz, self.token_budget[mod], self.dim, device=device)
                local = self._mask(self._add_embed(local, idx, 1, 1), present)
                tokens.append(local)
                masks.append(present.expand(-1, local.size(1)))

        if geo_tokens is not None:
            geo_tokens = geo_tokens + self.type_embed(torch.tensor(2, device=device))
            tokens.append(geo_tokens)
            masks.append(torch.ones(bsz, geo_tokens.size(1), dtype=torch.bool, device=device))
            summaries["geo"] = geo_tokens.mean(dim=1)
        else:
            summaries["geo"] = torch.zeros(bsz, self.dim, device=device)

        if prototype_tokens is not None:
            prototype_tokens = prototype_tokens + self.type_embed(torch.tensor(3, device=device))
            tokens.append(prototype_tokens)
            masks.append(torch.ones(bsz, prototype_tokens.size(1), dtype=torch.bool, device=device))
            summaries["prototype_memory"] = prototype_tokens.mean(dim=1)
        else:
            summaries["prototype_memory"] = torch.zeros(bsz, self.dim, device=device)

        return self.dropout(torch.cat(tokens, dim=1)), torch.cat(masks, dim=1), summaries


class BranchResidualHeads(nn.Module):
    """Fused heads plus learnable branch/prototype residual logits."""

    def __init__(self, dim: int, num_level0: int, num_family: int, num_genus: int, num_species: int):
        super().__init__()
        self.fused = HierarchyHeads(dim, num_level0, num_family, num_genus, num_species)
        self.optical = HierarchyHeads(dim, num_level0, num_family, num_genus, num_species)
        self.msi = HierarchyHeads(dim, num_level0, num_family, num_genus, num_species)
        self.sar = HierarchyHeads(dim, num_level0, num_family, num_genus, num_species)
        self.branch_lambdas = nn.ParameterDict({
            "optical": nn.Parameter(torch.tensor(0.20)),
            "msi": nn.Parameter(torch.tensor(0.08)),
            "sar": nn.Parameter(torch.tensor(0.03)),
            "prototype": nn.Parameter(torch.tensor(0.10)),
        })

    def forward(
        self,
        fused: torch.Tensor,
        summaries: Mapping[str, torch.Tensor],
        prototype_logits: Optional[Mapping[str, torch.Tensor]] = None,
        disable_branch: bool = False,
        modality_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, Dict[str, torch.Tensor]]]:
        fused_logits = self.fused(fused)
        branch_logits = {
            "optical": self.optical(summaries["optical"]),
            "msi": self.msi(summaries["msi"]),
            "sar": self.sar(summaries["sar"]),
        }
        final = {level: fused_logits[level].clone() for level in MODEL_LEVELS}
        if not disable_branch:
            mod_to_idx = {"optical": 0, "msi": 1, "sar": 2}
            for name, logits in branch_logits.items():
                lam = self.branch_lambdas[name].clamp(0.0, 0.5)
                for level in MODEL_LEVELS:
                    scale = lam
                    if modality_mask is not None:
                        present = modality_mask[:, mod_to_idx[name]:mod_to_idx[name] + 1].to(logits[level].dtype)
                        scale = scale * present
                    final[level] = final[level] + scale * logits[level]
        if prototype_logits is not None:
            lam = self.branch_lambdas["prototype"].clamp(0.0, 0.5)
            for level in MODEL_LEVELS:
                final[level] = final[level] + lam * prototype_logits[level]
        return final, {"fused": fused_logits, **branch_logits}


def _parameter_breakdown(root: nn.Module, modules: Mapping[str, Optional[object]]) -> Dict[str, Dict[str, float]]:
    out = {}
    for name, module in modules.items():
        if module is None:
            total = trainable = 0
        elif isinstance(module, nn.Parameter):
            total = module.numel()
            trainable = module.numel() if module.requires_grad else 0
        else:
            total = sum(p.numel() for p in module.parameters())
            trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
        out[name] = {
            "total": total,
            "trainable": trainable,
            "trainable_ratio": round(100.0 * trainable / max(total, 1), 4),
        }
    total = sum(p.numel() for p in root.parameters())
    trainable = sum(p.numel() for p in root.parameters() if p.requires_grad)
    out["total"] = {
        "total": total,
        "trainable": trainable,
        "trainable_ratio": round(100.0 * trainable / max(total, 1), 4),
    }
    return out
