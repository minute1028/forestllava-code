"""Shared classification training implementation for the ForestFusion visual-fusion stage."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Mapping, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from tqdm import tqdm

warnings.filterwarnings("ignore")

from forestllava.common.data.species_profiles import load_species_profiles  # noqa: E402
from forestllava.stage2_fusion.model.fusion.ocmrf import ForestCLIPOCMRF  # noqa: E402
from forestllava.stage2_fusion.model.fusion.ocmrf import score_prior_from_logits  # noqa: E402
from forestllava.stage2_fusion.model.fusion.ocmrf_score_guided import ForestCLIPScoreGuidedOCMRF  # noqa: E402
from forestllava.common.model.hierarchy_heads import HierarchyHeads  # noqa: E402
from forestllava.common.model.class_prototype_bank import MODEL_LEVELS  # noqa: E402
from forestllava.common.data.forest_fusion_dataset import ForestFusionDataset, collate_fn, build_label_mappings_from_rows, build_species_hierarchy_maps  # noqa: E402
from forestllava.common.data.forest_fusion_dataset import move_row_keys  # noqa: E402
from forestllava.stage2_fusion.model.fusion.shared_fusion import MODALITIES  # noqa: E402
from forestllava.stage2_fusion.training.train_fusion import (  # noqa: E402
    CSV_LEVELS,
    DEFAULT_CLIP_MODEL,
    DEFAULT_CKPT_ROOT,
    DEFAULT_EXP_ROOT,
    DEFAULT_GGT_CKPT,
    DEFAULT_LABEL_ROOT,
    DEFAULT_MSI_IMAGE_DIR,
    DEFAULT_OPT_IMAGE_DIR,
    DEFAULT_SAR_IMAGE_DIR,
    DEFAULT_SPECIES_PROFILE,
    DEFAULT_TEST_CSV,
    DEFAULT_TRAIN_CSV,
    DEFAULT_VAL_CSV,
    MODEL_TO_CSV,
    PURECLS_CKPT,
    SUBSETS,
    apply_config_defaults,
    apply_subset_mask,
    build_purecls_encoders,
    enrich_rows,
    finalize_metrics,
    labels_from_rows,
    load_yaml_config,
    rows_from_batch,
    sync_fusion_dataset_label_root,
    update_species_derived_metrics,
    build_pretrained_visual_encoders,
)
from forestllava.common.data.forest_fusion_dataset import build_image_index  # noqa: E402


DEFAULT_WARMUP_CKPT_ROOT = "outputs/checkpoints/stage2/forestfusion_warmup_dev"
DEFAULT_WARMUP_EXP_ROOT = "outputs/experiments/stage2/forestfusion_warmup"


def fusion_version_tag(args: argparse.Namespace) -> str:
    """Return normalized OCMRF version tag used in warmup result files."""
    return str(getattr(args, "fusion_model_version", "v25") or "v25").lower()


def fusion_display_name(args: argparse.Namespace) -> str:
    """Version-aware Stage A model name."""
    return (
        "ForestCLIP-OCMRF-V26-ScoreGuided"
        if fusion_version_tag(args) == "v26"
        else "ForestCLIP-OCMRF-V25"
    )


def fusion_stage_name(args: argparse.Namespace) -> str:
    """Version-aware Stage A identifier."""
    return (
        "v26_ocmrf_scoreguided_visual_fusion_cls_probe"
        if fusion_version_tag(args) == "v26"
        else "v25_ocmrf_visual_fusion_cls_probe"
    )


class VisualCosineHierarchyHead(nn.Module):
    """CLIP-like normalized prototype classifier for visual warmup."""

    def __init__(
        self,
        class_counts: Mapping[str, int],
        dim: int = 512,
        init_temperature: float = 0.07,
    ):
        super().__init__()
        self.prototypes = nn.ParameterDict({
            level: nn.Parameter(torch.randn(int(class_counts[level]), dim) * 0.02)
            for level in MODEL_LEVELS
        })
        self.logit_scale = nn.Parameter(torch.tensor(1.0 / init_temperature).log())

    def forward(self, image_feature: torch.Tensor) -> Dict[str, torch.Tensor]:
        z = F.normalize(image_feature, dim=-1)
        scale = self.logit_scale.exp().clamp(1.0, 100.0)
        return {
            level: scale * z @ F.normalize(proto, dim=-1).t()
            for level, proto in self.prototypes.items()
        }

    def parameter_breakdown(self) -> Dict[str, Dict[str, float]]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "visual_cosine_head": {
                "total": total,
                "trainable": trainable,
                "trainable_ratio": round(100.0 * trainable / max(total, 1), 4),
            }
        }


def _parse_csv_set(value: object) -> set[str]:
    return {str(x).strip().lower() for x in str(value or "").split(",") if str(x).strip()}


def _encoder_has_trainable_params(encoder: nn.Module) -> bool:
    return any(p.requires_grad for p in encoder.parameters())


def _freeze_encoder_norm_stats(encoder: nn.Module) -> None:
    """Keep BN/SyncBN running statistics fixed during low-LR encoder tuning."""
    norm_types = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)
    for module in encoder.modules():
        if isinstance(module, norm_types):
            module.eval()


def _matches_stagea_encoder_policy(name: str, policy: str, extra_keywords: set[str]) -> bool:
    policy = str(policy or "none").lower()
    lname = name.lower()
    if policy == "none":
        return False
    if policy == "all":
        return True

    head_keywords = {
        "classifier", "classifiers", "head", "heads",
        "global_proj", "global_projector", "token_proj", "token_projector",
        "pixel_token_proj", "effnet_token_proj", "feature_projector",
        "band_stat_proj", "decur_proj", "spectral_proj", "projection_head",
    }
    adapter_keywords = {
        "lora", "adapter", "spectral", "nir", "fusion", "fuser", "perceiver",
        "decur", "trait", "band_stat", "center", "speckle", "structure",
    }
    last_keywords = {
        "blocks.20", "blocks.21", "blocks.22", "blocks.23",
        "layers.2", "layers.3", "layer3", "layer4",
        "features.6", "features.7", "features.8", "stages.3", "stage4",
    }
    if extra_keywords and any(k in lname for k in extra_keywords):
        return True
    if policy == "keywords_only":
        return False
    if policy == "heads":
        return any(k in lname for k in head_keywords)
    if policy == "adapters":
        return any(k in lname for k in (head_keywords | adapter_keywords))
    if policy == "last":
        return any(k in lname for k in (head_keywords | last_keywords))
    if policy == "last_and_adapters":
        return any(k in lname for k in (head_keywords | adapter_keywords | last_keywords))
    raise ValueError(f"Unsupported encoder_unfreeze_policy={policy}")


def _stagea_modality_policy(args: argparse.Namespace, modality: str) -> str:
    """Return modality-specific encoder unfreeze policy with global fallback."""
    return str(getattr(args, f"{modality}_encoder_unfreeze_policy", "") or args.encoder_unfreeze_policy)


def _stagea_modality_keywords(args: argparse.Namespace, modality: str) -> set[str]:
    """Return global + modality-specific train keywords for encoder tuning."""
    keywords = set(_parse_csv_set(args.encoder_train_keywords))
    keywords.update(_parse_csv_set(getattr(args, f"{modality}_encoder_train_keywords", "")))
    return keywords


def set_stagea_encoder_trainability(
    encoders: Mapping[str, nn.Module],
    args: argparse.Namespace,
    epoch: int,
    force: Optional[bool] = None,
) -> Dict[str, Dict[str, float]]:
    """Stage A encoder tuning policy.

    epoch is zero-based.  encoder_unfreeze_epoch=6 means the displayed Epoch 6
    starts low-LR encoder fine-tuning.
    """
    allowed_modalities = _parse_csv_set(args.encoder_unfreeze_modalities)
    refreeze_epoch = int(getattr(args, "encoder_refreeze_epoch", 0) or 0)
    before_refreeze = refreeze_epoch <= 0 or (epoch + 1) < refreeze_epoch
    active = bool(force) if force is not None else (
        any(_stagea_modality_policy(args, mod).lower() != "none" for mod in encoders)
        and (epoch + 1) >= int(args.encoder_unfreeze_epoch)
        and before_refreeze
    )
    stats: Dict[str, Dict[str, float]] = {}
    for mod, enc in encoders.items():
        total = trainable = 0
        mod_allowed = mod.lower() in allowed_modalities or not allowed_modalities
        policy = _stagea_modality_policy(args, mod).lower()
        extra_keywords = _stagea_modality_keywords(args, mod)
        for name, param in enc.named_parameters():
            total += param.numel()
            train = (
                active
                and mod_allowed
                and _matches_stagea_encoder_policy(name, policy, extra_keywords)
            )
            param.requires_grad_(train)
            if train:
                trainable += param.numel()
        if active and trainable > 0:
            enc.train()
            if args.freeze_encoder_norm_stats:
                _freeze_encoder_norm_stats(enc)
        else:
            enc.eval()
        stats[mod] = {
            "total": float(total),
            "trainable": float(trainable),
            "trainable_ratio": round(100.0 * trainable / max(total, 1), 4),
        }
    return stats


def encoder_parameter_breakdown(encoders: Mapping[str, nn.Module]) -> Dict[str, Dict[str, float]]:
    stats: Dict[str, Dict[str, float]] = {}
    total_all = trainable_all = 0
    for mod, enc in encoders.items():
        total = sum(p.numel() for p in enc.parameters())
        trainable = sum(p.numel() for p in enc.parameters() if p.requires_grad)
        total_all += total
        trainable_all += trainable
        stats[f"{mod}_encoder"] = {
            "total": total,
            "trainable": trainable,
            "trainable_ratio": round(100.0 * trainable / max(total, 1), 4),
        }
    stats["encoders_total"] = {
        "total": total_all,
        "trainable": trainable_all,
        "trainable_ratio": round(100.0 * trainable_all / max(total_all, 1), 4),
    }
    return stats


def detach_feature_tree(feats: Mapping[str, Mapping[str, torch.Tensor]]) -> Dict[str, Dict[str, torch.Tensor]]:
    detached: Dict[str, Dict[str, torch.Tensor]] = {}
    for mod, values in feats.items():
        detached[mod] = {}
        for key, value in values.items():
            if isinstance(value, torch.Tensor):
                detached[mod][key] = value.detach()
            elif isinstance(value, Mapping):
                detached[mod][key] = {
                    k: v.detach() if isinstance(v, torch.Tensor) else v
                    for k, v in value.items()
                }
            else:
                detached[mod][key] = value
    return detached


def extract_stagea_encoder_features(
    encoders: Mapping[str, nn.Module],
    batch: Mapping[str, torch.Tensor],
    device: torch.device,
    *,
    use_geo: bool = False,
) -> Dict[str, Dict[str, torch.Tensor]]:
    """Extract modality features while preserving gradients for trainable encoders."""
    feats: Dict[str, Dict[str, torch.Tensor]] = {}
    rows = batch.get("csv_rows") or batch.get("text_data") or []
    geo = batch.get("geo", batch.get("aux_data")) if use_geo else None
    geo_mask = batch.get("geo_mask", batch.get("aux_mask")) if use_geo else None
    if isinstance(geo, torch.Tensor):
        geo = geo.to(device)
    if isinstance(geo_mask, torch.Tensor):
        geo_mask = geo_mask.to(device)

    for mod in MODALITIES:
        image_key = f"{mod}_images"
        images = batch[image_key].to(device) if image_key in batch else batch[mod].to(device)
        trainable = _encoder_has_trainable_params(encoders[mod])
        ctx = torch.enable_grad() if trainable and torch.is_grad_enabled() else torch.no_grad()
        with ctx:
            if mod == "msi":
                out = encoders[mod](
                    images, move_row_keys(rows), None, None, None,
                    geo=geo, geo_mask=geo_mask,
                )
            else:
                out = encoders[mod](images, geo=geo, geo_mask=geo_mask)

        # Every downstream confidence, margin, teacher and reliability signal
        # must use the active fusion dataset's class order.
        reindex = getattr(encoders[mod], "_forestclip_logit_reindex", {})
        logits = out.get("logits") if isinstance(out, Mapping) else None
        if isinstance(logits, Mapping) and isinstance(reindex, Mapping):
            out = dict(out)
            out["logits"] = dict(logits)
            for level, index in reindex.items():
                value = logits.get(level)
                if isinstance(value, torch.Tensor) and isinstance(index, torch.Tensor):
                    out["logits"][level] = value.index_select(1, index.to(value.device))

        def keep_or_detach(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            if t is None:
                return None
            t = t.float()
            return t if trainable else t.detach()

        feats[mod] = {
            "global_feature": keep_or_detach(out["global_feature"]),
            "tokens": keep_or_detach(out.get("tokens")),
        }
        for extra_key in ("early_tokens", "early_tokens_native", "mid_tokens", "mid_tokens_native"):
            value = out.get(extra_key)
            if isinstance(value, torch.Tensor):
                feats[mod][extra_key] = keep_or_detach(value)
        if isinstance(out.get("logits"), Mapping):
            feats[mod]["logits"] = {
                level: tensor.detach().float()
                for level, tensor in out["logits"].items()
                if isinstance(tensor, torch.Tensor)
            }
        if mod == "msi" and "spectral_feature" in out:
            feats[mod]["spectral_feature"] = keep_or_detach(out["spectral_feature"])
        if mod == "msi" and "decur_feature" in out:
            feats[mod]["decur_feature"] = keep_or_detach(out["decur_feature"])
    return feats


def _head_feature(out: Mapping[str, torch.Tensor], head_type: str) -> torch.Tensor:
    """Select the feature representation passed to the classification head."""
    if str(head_type).lower() == "cosine":
        return out["image_feature"]
    return out["fused_global_raw"]


def hierarchy_ce_loss(
    logits: Mapping[str, torch.Tensor],
    labels: Mapping[str, torch.Tensor],
    label_smoothing: float = 0.05,
    species_weight: float = 1.0,
    genus_weight: float = 0.25,
    family_weight: float = 0.15,
    level0_weight: float = 0.05,
) -> Dict[str, torch.Tensor]:
    weights = {
        "species": float(species_weight),
        "genus": float(genus_weight),
        "family": float(family_weight),
        "level0": float(level0_weight),
    }
    losses: Dict[str, torch.Tensor] = {}
    total = None
    for level in MODEL_LEVELS:
        ce = F.cross_entropy(logits[level], labels[level], label_smoothing=label_smoothing)
        losses[level] = ce
        contribution = weights[level] * ce
        total = contribution if total is None else total + contribution
    losses["total_ce"] = total if total is not None else next(iter(logits.values())).new_tensor(0.0)
    return losses


def group_query_hierarchy_aux_loss(
    model_output: Mapping[str, torch.Tensor],
    head: nn.Module,
    labels: Mapping[str, torch.Tensor],
    args: argparse.Namespace,
) -> torch.Tensor:
    """Light CE for O/M/S dedicated query pools.

    This is intentionally narrow: it only supervises the first three grouped
    query pools, so each modality-specific read receives a direct gradient.
    Cross queries remain governed by the main fused-feature loss.
    """
    group_features = model_output.get("group_query_features")
    group_mask = model_output.get("group_query_mask")
    image_feature = model_output.get("image_feature")
    if not isinstance(group_features, torch.Tensor) or not isinstance(group_mask, torch.Tensor):
        if isinstance(image_feature, torch.Tensor):
            return image_feature.new_tensor(0.0)
        return next(iter(labels.values())).new_tensor(0.0, dtype=torch.float32)
    if group_features.ndim != 3 or group_features.size(1) < 1:
        return group_features.new_tensor(0.0)
    group_count = min(3, int(group_features.size(1)))
    feats = group_features[:, :group_count]
    mask = group_mask[:, :group_count].reshape(-1).to(device=feats.device, dtype=torch.bool)
    if not mask.any():
        return group_features.new_tensor(0.0)
    B, G, D = feats.shape
    flat_feats = feats.reshape(B * G, D)[mask]
    aux_labels = {
        level: labels[level].view(B, 1).expand(B, G).reshape(B * G)[mask]
        for level in MODEL_LEVELS
    }
    aux_logits = head(flat_feats)
    aux_parts = hierarchy_ce_loss(
        aux_logits,
        aux_labels,
        label_smoothing=args.label_smoothing,
        species_weight=args.species_loss_weight,
        genus_weight=args.genus_loss_weight,
        family_weight=args.family_loss_weight,
        level0_weight=args.level0_loss_weight,
    )
    return aux_parts["total_ce"]


def hierarchy_kl_loss(
    student_logits: Mapping[str, torch.Tensor],
    teacher_logits: Mapping[str, torch.Tensor],
    temperature: float = 2.0,
    species_weight: float = 1.0,
    genus_weight: float = 0.20,
    family_weight: float = 0.10,
    level0_weight: float = 0.05,
) -> torch.Tensor:
    """Distill frozen PureCLS logits into the Stage A fusion head."""
    weights = {
        "species": float(species_weight),
        "genus": float(genus_weight),
        "family": float(family_weight),
        "level0": float(level0_weight),
    }
    total = None
    temp = float(temperature)
    for level in MODEL_LEVELS:
        if level not in student_logits or level not in teacher_logits:
            continue
        kl = F.kl_div(
            F.log_softmax(student_logits[level].float() / temp, dim=-1),
            F.softmax(teacher_logits[level].detach().float() / temp, dim=-1),
            reduction="batchmean",
        ) * (temp * temp)
        contribution = weights[level] * kl
        total = contribution if total is None else total + contribution
    if total is None:
        any_logit = next(iter(student_logits.values()))
        return any_logit.new_tensor(0.0)
    return total


def subset_gain_loss_from_logits(
    oms_logits: Mapping[str, torch.Tensor],
    subset_logits: Mapping[str, Mapping[str, torch.Tensor]],
    labels: Mapping[str, torch.Tensor],
    margin: float = 0.05,
    levels: str = "species",
    uncertain_boost: float = 0.0,
    uncertain_margin: float = 0.12,
    uncertain_temperature: float = 0.05,
) -> torch.Tensor:
    """Encourage the full Optical-MSI-SAR path to score the target above its modality subsets."""
    requested = [x.strip() for x in str(levels or "species").split(",") if x.strip()]
    valid_levels = [level for level in requested if level in oms_logits and level in labels]
    if not valid_levels or not subset_logits:
        return next(iter(oms_logits.values())).new_tensor(0.0)
    total = None
    count = 0
    for level in valid_levels:
        target = labels[level].view(-1, 1)
        oms_true = oms_logits[level].gather(1, target).squeeze(1)
        subset_true_scores = []
        for logits_by_level in subset_logits.values():
            if level in logits_by_level:
                subset_true_scores.append(logits_by_level[level].detach().gather(1, target).squeeze(1))
        if not subset_true_scores:
            continue
        best_subset = torch.stack(subset_true_scores, dim=0).max(dim=0).values
        per_sample = F.softplus(best_subset + float(margin) - oms_true)
        if (
            level == "species"
            and float(uncertain_boost) > 0
            and "O" in subset_logits
            and "species" in subset_logits["O"]
        ):
            with torch.no_grad():
                o_logits = subset_logits["O"]["species"].detach().float()
                o_probs = F.softmax(o_logits, dim=-1)
                top2 = o_probs.topk(min(2, o_probs.size(-1)), dim=-1).values
                o_margin = top2[:, 0] - (top2[:, 1] if top2.size(1) > 1 else 0.0)
                uncertainty = torch.sigmoid(
                    (float(uncertain_margin) - o_margin) / max(float(uncertain_temperature), 1e-4)
                )
                sample_weight = 1.0 + float(uncertain_boost) * uncertainty
            loss = (per_sample * sample_weight).sum() / sample_weight.sum().clamp_min(1.0)
        else:
            loss = per_sample.mean()
        total = loss if total is None else total + loss
        count += 1
    if total is None:
        return next(iter(oms_logits.values())).new_tensor(0.0)
    return total / max(count, 1)


def _aggregate_species_logits(
    species_logits: torch.Tensor,
    species_to_level: torch.Tensor,
    num_classes: int,
) -> torch.Tensor:
    """Aggregate species logits into coarser taxonomy logits by max pooling."""
    logits = species_logits.float()
    out = logits.new_full((logits.size(0), int(num_classes)), -1e4)
    idx = species_to_level.to(device=logits.device, dtype=torch.long).view(1, -1).expand_as(logits)
    return out.scatter_reduce(1, idx, logits, reduce="amax", include_self=True)


def species_hierarchy_consistency_loss(
    logits: Mapping[str, torch.Tensor],
    labels: Mapping[str, torch.Tensor],
    hierarchy_maps: Mapping[str, torch.Tensor],
    args: argparse.Namespace,
) -> torch.Tensor:
    """Make final species logits obey genus/family/level0 supervision.

    Independent hierarchy heads can look good while the species Top-5 still
    jumps across families.  This loss supervises taxonomy derived directly
    from the species logits, so the ranking used for final metrics is kept
    hierarchy-consistent.
    """
    species_logits = logits.get("species")
    if not isinstance(species_logits, torch.Tensor):
        return next(iter(logits.values())).new_tensor(0.0)
    specs = (
        ("genus", "species_to_genus", "species_hierarchy_genus_weight"),
        ("family", "species_to_family", "species_hierarchy_family_weight"),
        ("level0", "species_to_level0", "species_hierarchy_level0_weight"),
    )
    total = species_logits.new_tensor(0.0)
    smoothing = min(float(getattr(args, "label_smoothing", 0.05)), 0.03)
    for level, map_name, weight_name in specs:
        weight = float(getattr(args, weight_name, 0.0))
        mapping = hierarchy_maps.get(map_name) if isinstance(hierarchy_maps, Mapping) else None
        if weight <= 0.0 or not isinstance(mapping, torch.Tensor) or level not in labels:
            continue
        num_classes = int(mapping.max().detach().item()) + 1 if mapping.numel() else int(labels[level].max().item()) + 1
        coarse_logits = _aggregate_species_logits(species_logits, mapping, num_classes)
        total = total + weight * F.cross_entropy(coarse_logits, labels[level], label_smoothing=smoothing)
    return total


def scheduled_weight(
    base: float,
    epoch: int,
    start_epoch: int = 0,
    final: Optional[float] = None,
    decay_start_epoch: int = 0,
    decay_epochs: int = 0,
) -> float:
    """Epoch-level scalar schedule; defaults keep legacy constant behavior."""
    value = float(base)
    display_epoch = int(epoch) + 1
    if display_epoch < int(start_epoch):
        return 0.0
    if final is None or int(decay_epochs) <= 0 or int(decay_start_epoch) <= 0:
        return value
    if display_epoch < int(decay_start_epoch):
        return value
    progress = min(
        max((display_epoch - int(decay_start_epoch) + 1) / max(int(decay_epochs), 1), 0.0),
        1.0,
    )
    return value + (float(final) - value) * progress


def supervised_contrastive_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.15,
) -> torch.Tensor:
    """Pull same-species visual features together and separate features from different species."""
    z = F.normalize(features.float(), dim=-1)
    labels = labels.view(-1, 1)
    logits = z @ z.t() / max(float(temperature), 1e-6)
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    self_mask = torch.eye(z.size(0), device=z.device, dtype=torch.bool)
    pos_mask = (labels == labels.t()) & (~self_mask)
    if not bool(pos_mask.any().item()):
        return z.new_tensor(0.0)
    logits = logits.masked_fill(self_mask, -1e4)
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    pos_count = pos_mask.sum(dim=1).clamp_min(1)
    loss = -(log_prob * pos_mask.float()).sum(dim=1) / pos_count
    valid = pos_mask.any(dim=1)
    return loss[valid].mean()


def _select_teacher_logits(feats: Mapping[str, Mapping[str, torch.Tensor]], modality: str = "optical") -> Optional[Dict[str, torch.Tensor]]:
    source = feats.get(modality, {})
    logits = source.get("logits")
    if not isinstance(logits, Mapping):
        return None
    return {k: v for k, v in logits.items() if isinstance(v, torch.Tensor)}


def _all_modality_logits(
    feats: Mapping[str, Mapping[str, torch.Tensor]],
    level: str = "species",
) -> Optional[Dict[str, torch.Tensor]]:
    out: Dict[str, torch.Tensor] = {}
    for mod in MODALITIES:
        logits = feats.get(mod, {}).get("logits")
        if not isinstance(logits, Mapping) or not isinstance(logits.get(level), torch.Tensor):
            return None
        out[mod] = logits[level]
    return out


def _score_prior_for_subset(
    score_logits: Optional[Mapping[str, torch.Tensor]],
    modality_mask: torch.Tensor,
    args: argparse.Namespace,
) -> Optional[torch.Tensor]:
    if not args.score_guidance_enabled or score_logits is None:
        return None
    return score_prior_from_logits(
        score_logits,
        modality_mask=modality_mask,
        temperature=args.score_prior_temperature,
    )


def _weighted_teacher_logits(
    logits_by_mod: Mapping[str, torch.Tensor],
    score_prior: Optional[torch.Tensor],
    modality_mask: torch.Tensor,
    teacher_mode: str = "prior",
    fixed_weights: Optional[str] = None,
    prior_mix: float = 0.0,
) -> torch.Tensor:
    stacked = torch.stack([logits_by_mod[mod].float() for mod in MODALITIES], dim=1)
    mode = str(teacher_mode or "prior").lower()
    use_fixed = mode in {"fixed_weighted_logit", "fixed_prior_mix", "fixed_weighted_logit_prior_mix"}
    if use_fixed:
        raw = [
            float(x.strip())
            for x in str(fixed_weights or "1.0,0.45,0.05").replace(";", ",").split(",")
            if x.strip()
        ]
        if len(raw) != len(MODALITIES):
            raise ValueError(
                f"score_teacher_fixed_weights must contain {len(MODALITIES)} values; got {raw}"
            )
        weights = torch.tensor(raw, dtype=stacked.dtype, device=stacked.device).view(1, -1)
        weights = weights * modality_mask.float().to(stacked.device)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        mix = float(max(0.0, min(float(prior_mix), 1.0)))
        if mix > 0.0 and score_prior is not None:
            prior_weights = score_prior.float().to(stacked.device)
            prior_weights = prior_weights * modality_mask.float().to(stacked.device)
            prior_weights = prior_weights / prior_weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            weights = (1.0 - mix) * weights + mix * prior_weights
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    elif score_prior is None:
        weights = modality_mask.float().to(stacked.device)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1.0)
    else:
        weights = score_prior.float().to(stacked.device)
    return (weights.unsqueeze(-1) * stacked).sum(dim=1)


def score_guidance_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 2.0,
) -> torch.Tensor:
    temp = float(max(temperature, 1e-3))
    return F.kl_div(
        F.log_softmax(student_logits.float() / temp, dim=-1),
        F.softmax(teacher_logits.detach().float() / temp, dim=-1),
        reduction="batchmean",
    ) * (temp * temp)


def make_dataloaders(args: argparse.Namespace):
    opt_ix = build_image_index(args.opt_image_dir)
    msi_ix = build_image_index(args.msi_image_dir)
    sar_ix = build_image_index(args.sar_image_dir)
    print(f"  Image indices: opt={len(opt_ix)}, msi={len(msi_ix)}, sar={len(sar_ix)}")

    train_dataset = ForestFusionDataset(
        csv_path=args.train_csv,
        max_samples=args.max_train_samples,
        opt_ix=opt_ix,
        msi_ix=msi_ix,
        sar_ix=sar_ix,
        modality_dropout_p=args.modality_dropout_p,
        double_drop_p=args.double_drop_p,
        ensure_at_least=args.ensure_at_least,
        optical_resize_to=getattr(args, "optical_resize_to", None),
        training=True,
        train_augment=args.train_augment,
        aug_rotate90_p=args.aug_rotate90_p,
        aug_hflip_p=args.aug_hflip_p,
        aug_vflip_p=args.aug_vflip_p,
        aug_optical_jitter=args.aug_optical_jitter,
        aug_rotate90_optical=args.aug_rotate90_optical,
        aug_rotate90_msi=args.aug_rotate90_msi,
        aug_rotate90_sar=args.aug_rotate90_sar,
        aug_flip_optical=args.aug_flip_optical,
        aug_flip_msi=args.aug_flip_msi,
        aug_flip_sar=args.aug_flip_sar,
        mask_images_on_dropout=args.mask_images_on_dropout,
        protect_optical_dropout=args.protect_optical_dropout,
        modality_mask_policy=args.modality_mask_policy,
        full_modality_probability=args.full_modality_probability,
    )
    val_dataset = ForestFusionDataset(
        csv_path=args.val_csv,
        max_samples=args.max_val_samples,
        opt_ix=opt_ix,
        msi_ix=msi_ix,
        sar_ix=sar_ix,
        modality_dropout_p=0.0,
        ensure_at_least=3,
        optical_resize_to=getattr(args, "optical_resize_to", None),
    )
    test_dataset = ForestFusionDataset(
        csv_path=args.test_csv,
        max_samples=args.max_test_samples,
        opt_ix=opt_ix,
        msi_ix=msi_ix,
        sar_ix=sar_ix,
        modality_dropout_p=0.0,
        ensure_at_least=3,
        optical_resize_to=getattr(args, "optical_resize_to", None),
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )
    return train_loader, val_loader, test_loader


def build_visual_model(args: argparse.Namespace, device: torch.device) -> ForestCLIPOCMRF:
    model_cls = ForestCLIPScoreGuidedOCMRF if str(args.fusion_model_version).lower() == "v26" else ForestCLIPOCMRF
    model = model_cls(
        ggt_checkpoint_path=DEFAULT_GGT_CKPT,
        clip_model_name=DEFAULT_CLIP_MODEL,
        common_dim=args.common_dim,
        num_fusion_queries=args.num_fusion_queries,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        num_routed_experts=args.num_routed_experts,
        use_moe=not args.no_moe,
        moe_gate_temperature=args.moe_gate_temperature,
        moe_gate_dropout=args.moe_gate_dropout,
        use_global_summary_tokens=args.use_global_summary_tokens,
        use_pairwise_interaction_tokens=args.use_pairwise_interaction_tokens,
        use_missing_tokens=args.use_missing_tokens,
        use_missing_completion=args.use_missing_completion,
        token_budget_optical=args.token_budget_optical,
        token_budget_msi=args.token_budget_msi,
        token_budget_sar=args.token_budget_sar,
        use_multilevel_tokens=args.use_multilevel_tokens,
        mid_token_budget_optical=args.mid_token_budget_optical,
        early_token_budget_msi=args.early_token_budget_msi,
        mid_token_budget_msi=args.mid_token_budget_msi,
        mid_token_budget_sar=args.mid_token_budget_sar,
        early_token_scale_init=args.early_token_scale_init,
        mid_token_scale_init=args.mid_token_scale_init,
        dropout=args.dropout,
        tune_text="frozen",
        tune_geo="frozen",
        local_files_only=True,
        use_image_geo=not args.disable_geo,
        use_geo_tokens=(not args.disable_geo) if args.use_geo_tokens is None else args.use_geo_tokens,
        use_final_geo_fusion=(not args.disable_geo) if args.use_final_geo_fusion is None else args.use_final_geo_fusion,
        geo_residual_scale_max=args.geo_residual_scale_max,
        image_geo_fusion_mode=args.image_geo_fusion_mode,
        prompt_style="sentence",
        text_context_mode="sentence",
        use_optical_anchor=args.use_optical_anchor,
        fusion_center=args.fusion_center,
        anchor_residual_init=args.anchor_residual_init,
        anchor_residual_max=args.anchor_residual_max,
        anchor_optical_bias=args.anchor_optical_bias,
        anchor_msi_bias=args.anchor_msi_bias,
        anchor_sar_bias=args.anchor_sar_bias,
        use_complementarity_pairwise_gate=args.use_complementarity_pairwise_gate,
        pairwise_gate_min_scale=args.pairwise_gate_min_scale,
        pairwise_gate_max_scale=args.pairwise_gate_max_scale,
        use_mask_conditioned_residual=args.use_mask_conditioned_residual,
        single_residual_max=args.single_residual_max,
        two_residual_max=args.two_residual_max,
        full_residual_max=args.full_residual_max,
        score_guidance_enabled=args.score_guidance_enabled,
        score_guidance_strength=args.score_guidance_strength,
        score_guidance_floor=args.score_guidance_floor,
        score_guided_pool_strength=args.score_guided_pool_strength,
        optical_output_skip=args.optical_output_skip,
        use_grouped_bottleneck=args.use_grouped_bottleneck,
        grouped_queries_optical=args.grouped_queries_optical,
        grouped_queries_msi=args.grouped_queries_msi,
        grouped_queries_sar=args.grouped_queries_sar,
        grouped_queries_cross=args.grouped_queries_cross,
        use_mix_gate=args.use_mix_gate,
        fixed_bottleneck_mix=args.fixed_bottleneck_mix,
        use_alignment_adapter=args.use_alignment_adapter,
        alignment_adapter_scale=args.alignment_adapter_scale,
    ).to(device)
    # Stage A does not train the text tower or CLIP temperature; the text tower is present for model compatibility.
    for p in model.context_encoder.parameters():
        p.requires_grad_(False)
    model.logit_scale.requires_grad_(False)
    return model


def train_epoch(
    model: ForestCLIPOCMRF,
    head: nn.Module,
    cosine_head: Optional[VisualCosineHierarchyHead],
    encoders: Mapping[str, nn.Module],
    score_teacher_encoders: Optional[Mapping[str, nn.Module]],
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    scheduler: Optional[LambdaLR],
    mappings: Mapping[str, Mapping[str, int]],
    hierarchy_maps: Mapping[str, torch.Tensor],
    device: torch.device,
    args: argparse.Namespace,
    epoch: int = 0,
) -> Dict[str, float]:
    model.train()
    head.train()
    if cosine_head is not None:
        cosine_head.train()
    model.context_encoder.eval()
    for enc in encoders.values():
        if _encoder_has_trainable_params(enc):
            enc.train()
            if args.freeze_encoder_norm_stats:
                _freeze_encoder_norm_stats(enc)
        else:
            enc.eval()
    if score_teacher_encoders is not None:
        for enc in score_teacher_encoders.values():
            enc.eval()

    running = {
        "total": 0.0,
        "species": 0.0,
        "genus": 0.0,
        "family": 0.0,
        "level0": 0.0,
        "cosine": 0.0,
        "supcon": 0.0,
        "teacher": 0.0,
        "score_guidance": 0.0,
        "anchor": 0.0,
        "group_query_aux": 0.0,
        "aux_subset": 0.0,
        "subset_gain": 0.0,
        "missing_consistency": 0.0,
        "species_hierarchy_consistency": 0.0,
        "entropy": 0.0,
    }
    steps = 0
    optimizer.zero_grad(set_to_none=True)
    grad_accum = max(1, int(args.grad_accum))
    aux_subset_weight_eff = scheduled_weight(
        float(args.aux_subset_weight),
        epoch,
        final=getattr(args, "aux_subset_final_weight", None),
        decay_start_epoch=int(getattr(args, "aux_subset_decay_start_epoch", 0)),
        decay_epochs=int(getattr(args, "aux_subset_decay_epochs", 0)),
    )
    group_query_aux_weight_eff = scheduled_weight(
        float(getattr(args, "group_query_aux_weight", 0.0)),
        epoch,
        final=getattr(args, "group_query_aux_final_weight", None),
        decay_start_epoch=int(getattr(args, "group_query_aux_decay_start_epoch", 0)),
        decay_epochs=int(getattr(args, "group_query_aux_decay_epochs", 0)),
    )
    subset_gain_weight_eff = scheduled_weight(
        float(args.subset_gain_weight),
        epoch,
        start_epoch=int(getattr(args, "subset_gain_start_epoch", 0)),
        final=getattr(args, "subset_gain_final_weight", None),
        decay_start_epoch=int(getattr(args, "subset_gain_decay_start_epoch", 0)),
        decay_epochs=int(getattr(args, "subset_gain_decay_epochs", 0)),
    )

    for batch_idx, batch in enumerate(tqdm(loader, desc="train", leave=False)):
        feats = extract_stagea_encoder_features(encoders, batch, device, use_geo=args.encoder_use_geo)
        score_feats = (
            extract_stagea_encoder_features(score_teacher_encoders, batch, device, use_geo=args.score_teacher_use_geo)
            if score_teacher_encoders is not None and args.score_guidance_enabled
            else None
        )
        score_logits = _all_modality_logits(score_feats or feats, args.score_guidance_level)
        bsz = feats["optical"]["global_feature"].size(0)
        modality_mask = batch["modality_mask"].float().to(device)
        score_prior = _score_prior_for_subset(score_logits, modality_mask, args)
        geo = batch["geo"].to(device)
        geo_mask = batch["geo_mask"].to(device)
        labels = labels_from_rows(rows_from_batch(batch), mappings, device)

        amp_enabled = scaler.is_enabled() and device.type == "cuda"
        with autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
            out = model.encode_image(
                feats["optical"],
                feats["msi"],
                feats["sar"],
                geo=geo,
                geo_mask=geo_mask,
                modality_mask=modality_mask,
                score_prior=score_prior,
            )
            logits = head(_head_feature(out, args.head_type))
            loss_parts = hierarchy_ce_loss(
                logits,
                labels,
                label_smoothing=args.label_smoothing,
                species_weight=args.species_loss_weight,
                genus_weight=args.genus_loss_weight,
                family_weight=args.family_loss_weight,
                level0_weight=args.level0_loss_weight,
            )
            entropy_loss = out.get("moe_aux_loss", torch.zeros((), device=device))
            total = args.visual_ce_weight * loss_parts["total_ce"] + args.entropy_weight * entropy_loss

            species_hierarchy_loss = torch.zeros((), device=device)
            if float(getattr(args, "species_hierarchy_consistency_weight", 0.0)) > 0:
                species_hierarchy_loss = species_hierarchy_consistency_loss(logits, labels, hierarchy_maps, args)
                total = total + float(args.species_hierarchy_consistency_weight) * species_hierarchy_loss

            supcon_loss = torch.zeros((), device=device)
            if args.supcon_weight > 0:
                supcon_loss = supervised_contrastive_loss(
                    out["image_feature"],
                    labels["species"],
                    temperature=args.supcon_temperature,
                )
                total = total + args.supcon_weight * supcon_loss

            cosine_loss = torch.zeros((), device=device)
            if cosine_head is not None and args.cosine_aux_weight > 0:
                cosine_logits = cosine_head(out["image_feature"])
                cosine_parts = hierarchy_ce_loss(
                    cosine_logits,
                    labels,
                    label_smoothing=args.label_smoothing,
                    species_weight=args.species_loss_weight,
                    genus_weight=args.genus_loss_weight,
                    family_weight=args.family_loss_weight,
                    level0_weight=args.level0_loss_weight,
                )
                cosine_loss = cosine_parts["total_ce"]
                total = total + args.cosine_aux_weight * cosine_loss

            teacher_loss = torch.zeros((), device=device)
            teacher_logits = _select_teacher_logits(score_feats or feats, args.teacher_modality)
            if teacher_logits is not None and args.teacher_kl_weight > 0:
                teacher_loss = hierarchy_kl_loss(
                    logits,
                    teacher_logits,
                    temperature=args.teacher_kl_temperature,
                    species_weight=args.species_loss_weight,
                    genus_weight=args.genus_loss_weight,
                    family_weight=args.family_loss_weight,
                    level0_weight=args.level0_loss_weight,
                )
                total = total + args.teacher_kl_weight * teacher_loss

            score_guidance_loss = torch.zeros((), device=device)
            if args.score_distill_weight > 0 and score_logits is not None and "species" in logits:
                weighted_teacher = _weighted_teacher_logits(
                    score_logits,
                    score_prior,
                    modality_mask,
                    teacher_mode=args.score_teacher_mode,
                    fixed_weights=args.score_teacher_fixed_weights,
                    prior_mix=args.score_teacher_prior_mix,
                )
                score_guidance_loss = score_guidance_kl_loss(
                    logits["species"],
                    weighted_teacher,
                    temperature=args.score_distill_temperature,
                )
                total = total + args.score_distill_weight * score_guidance_loss

            anchor_loss = torch.zeros((), device=device)
            if args.anchor_feature_weight > 0 and "optical_global" in out:
                anchor_loss = (1.0 - F.cosine_similarity(
                    F.normalize(out["image_feature"], dim=-1),
                    F.normalize(out["optical_global"].detach(), dim=-1),
                    dim=-1,
                )).mean()
                total = total + args.anchor_feature_weight * anchor_loss

            group_query_aux_loss = torch.zeros((), device=device)
            if group_query_aux_weight_eff > 0:
                group_query_aux_loss = group_query_hierarchy_aux_loss(out, head, labels, args)
                total = total + group_query_aux_weight_eff * group_query_aux_loss

            aux_subset_loss = torch.zeros((), device=device)
            subset_gain_loss = torch.zeros((), device=device)
            missing_consistency_loss = torch.zeros((), device=device)
            if args.missing_consistency_weight > 0 and modality_mask.sum(dim=1).lt(2.999).any():
                full_mask = torch.ones_like(modality_mask)
                full_score_prior = _score_prior_for_subset(score_logits, full_mask, args)
                with torch.no_grad():
                    full_out = model.encode_image(
                        feats["optical"],
                        feats["msi"],
                        feats["sar"],
                        geo=geo,
                        geo_mask=geo_mask,
                        modality_mask=full_mask,
                        score_prior=full_score_prior,
                    )
                miss_sample = modality_mask.sum(dim=1).lt(2.999).float()
                per_sample = 1.0 - F.cosine_similarity(
                    F.normalize(out["image_feature"], dim=-1),
                    F.normalize(full_out["image_feature"].detach(), dim=-1),
                    dim=-1,
                )
                missing_consistency_loss = (per_sample * miss_sample).sum() / miss_sample.sum().clamp_min(1.0)
                total = total + args.missing_consistency_weight * missing_consistency_loss
            needs_subset_forward = aux_subset_weight_eff > 0 or subset_gain_weight_eff > 0
            if needs_subset_forward:
                aux_feats = detach_feature_tree(feats) if args.detach_aux_subset_encoder_features else feats
                aux_subsets = [s.strip() for s in str(args.aux_subset_train).split(",") if s.strip()]
                subset_logits_for_gain: Dict[str, Mapping[str, torch.Tensor]] = {}
                for subset in aux_subsets:
                    subset_mask = apply_subset_mask(modality_mask, subset)
                    subset_score_prior = _score_prior_for_subset(score_logits, subset_mask, args)
                    aux_out = model.encode_image(
                        aux_feats["optical"],
                        aux_feats["msi"],
                        aux_feats["sar"],
                        geo=geo,
                        geo_mask=geo_mask,
                        modality_mask=subset_mask,
                        score_prior=subset_score_prior,
                    )
                    aux_logits = head(_head_feature(aux_out, args.head_type))
                    subset_logits_for_gain[subset] = aux_logits
                    if aux_subset_weight_eff > 0:
                        aux_parts = hierarchy_ce_loss(
                            aux_logits,
                            labels,
                            label_smoothing=args.label_smoothing,
                            species_weight=args.species_loss_weight,
                            genus_weight=args.genus_loss_weight,
                            family_weight=args.family_loss_weight,
                            level0_weight=args.level0_loss_weight,
                        )
                        aux_subset_loss = aux_subset_loss + aux_parts["total_ce"]
                if subset_gain_weight_eff > 0 and subset_logits_for_gain:
                    subset_gain_loss = subset_gain_loss_from_logits(
                        logits,
                        subset_logits_for_gain,
                        labels,
                        margin=args.subset_gain_margin,
                        levels=args.subset_gain_levels,
                        uncertain_boost=float(getattr(args, "subset_gain_uncertain_boost", 0.0)),
                        uncertain_margin=float(getattr(args, "subset_gain_uncertain_margin", 0.12)),
                        uncertain_temperature=float(getattr(args, "subset_gain_uncertain_temperature", 0.05)),
                    )
                    total = total + subset_gain_weight_eff * subset_gain_loss
                if aux_subsets:
                    if aux_subset_weight_eff > 0:
                        aux_subset_loss = aux_subset_loss / len(aux_subsets)
                        total = total + aux_subset_weight_eff * aux_subset_loss

        if not torch.isfinite(total).item():
            raise FloatingPointError(f"Non-finite Stage A loss at batch={batch_idx}")

        scaler.scale(total / grad_accum).backward()
        should_step = ((batch_idx + 1) % grad_accum == 0) or (batch_idx + 1 == len(loader))
        if should_step:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for group in optimizer.param_groups for p in group["params"] if p.requires_grad],
                args.grad_clip,
            )
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if scheduler is not None:
                scheduler.step()

        running["total"] += float(total.detach().cpu())
        running["entropy"] += float(entropy_loss.detach().cpu())
        running["cosine"] += float(cosine_loss.detach().cpu())
        running["supcon"] += float(supcon_loss.detach().cpu())
        running["teacher"] += float(teacher_loss.detach().cpu())
        running["score_guidance"] += float(score_guidance_loss.detach().cpu())
        running["anchor"] += float(anchor_loss.detach().cpu())
        running["group_query_aux"] += float(group_query_aux_loss.detach().cpu())
        running["aux_subset"] += float(aux_subset_loss.detach().cpu())
        running["subset_gain"] += float(subset_gain_loss.detach().cpu())
        running["missing_consistency"] += float(missing_consistency_loss.detach().cpu())
        running["species_hierarchy_consistency"] += float(species_hierarchy_loss.detach().cpu())
        for level in MODEL_LEVELS:
            running[level] += float(loss_parts[level].detach().cpu())
        steps += 1

        if args.log_interval > 0 and (batch_idx + 1) % args.log_interval == 0:
            avg = {k: v / max(steps, 1) for k, v in running.items()}
            tqdm.write(
                f"  step {batch_idx + 1}/{len(loader)} "
                f"total={avg['total']:.4f} sp={avg['species']:.4f} "
                f"g={avg['genus']:.4f} f={avg['family']:.4f} "
                f"l0={avg['level0']:.4f} cos={avg['cosine']:.4f} "
                f"sup={avg['supcon']:.4f} tea={avg['teacher']:.4f} anc={avg['anchor']:.4f} "
                f"gq={avg['group_query_aux']:.4f} "
                f"sg={avg.get('score_guidance', 0.0):.4f} "
                f"aux={avg['aux_subset']:.4f} gain={avg['subset_gain']:.4f} "
                f"miss={avg['missing_consistency']:.4f} "
                f"shc={avg['species_hierarchy_consistency']:.4f} ent={avg['entropy']:.4f}"
            )

    return {k: v / max(steps, 1) for k, v in running.items()}


@torch.no_grad()
def evaluate_visual(
    model: ForestCLIPOCMRF,
    head: nn.Module,
    encoders: Mapping[str, nn.Module],
    score_teacher_encoders: Optional[Mapping[str, nn.Module]],
    loader: DataLoader,
    mappings: Mapping[str, Mapping[str, int]],
    hierarchy_maps: Mapping[str, torch.Tensor],
    device: torch.device,
    head_type: str = "cosine",
    subsets: Optional[List[str]] = None,
    score_prior_temperature: float = 0.35,
    scores_path: Optional[Path] = None,
) -> Dict[str, Mapping[str, Mapping[str, float]]]:
    model.eval()
    head.eval()
    for enc in encoders.values():
        enc.eval()
    if score_teacher_encoders is not None:
        for enc in score_teacher_encoders.values():
            enc.eval()

    eval_subsets = subsets or ["OMS"]
    buckets = {
        subset: {level: {"top1": 0, "top5": 0, "total": 0} for level in MODEL_LEVELS}
        for subset in eval_subsets
    }
    independent = {
        subset: {level: {"top1": 0, "top5": 0, "total": 0} for level in MODEL_LEVELS}
        for subset in eval_subsets
    }

    ids, predictions = [], {k: [] for k in eval_subsets}
    for batch in tqdm(loader, desc="eval", leave=False):
        if scores_path:
            ids.extend(row["sample_id"] for row in batch["csv_rows"])
        feats = extract_stagea_encoder_features(encoders, batch, device, use_geo=False)
        score_feats = (
            extract_stagea_encoder_features(score_teacher_encoders, batch, device, use_geo=False)
            if score_teacher_encoders is not None and getattr(model, "score_guidance_enabled", False)
            else None
        )
        score_logits = _all_modality_logits(score_feats or feats, "species")
        base_mask = batch["modality_mask"].float().to(device)
        geo = batch["geo"].to(device)
        geo_mask = batch["geo_mask"].to(device)
        labels = labels_from_rows(rows_from_batch(batch), mappings, device)

        for subset in eval_subsets:
            mask = apply_subset_mask(base_mask, subset)
            score_prior = (
                score_prior_from_logits(score_logits, mask, temperature=score_prior_temperature)
                if score_logits is not None and getattr(model, "score_guidance_enabled", False)
                else None
            )
            out = model.encode_image(
                feats["optical"],
                feats["msi"],
                feats["sar"],
                geo=geo,
                geo_mask=geo_mask,
                modality_mask=mask,
                score_prior=score_prior,
            )
            logits = head(_head_feature(out, head_type))
            if scores_path:
                predictions[subset].append(logits["species"].detach().cpu())
            update_species_derived_metrics(buckets[subset], logits["species"], labels, hierarchy_maps)

            for level in MODEL_LEVELS:
                scores = logits[level]
                k = min(5, scores.size(1))
                top1 = scores.argmax(dim=-1)
                top5 = scores.topk(k, dim=-1).indices
                independent[subset][level]["total"] += int(scores.size(0))
                independent[subset][level]["top1"] += int((top1 == labels[level]).sum().item())
                independent[subset][level]["top5"] += int((top5 == labels[level].view(-1, 1)).any(dim=1).sum().item())

    if scores_path:
        torch.save(dict(ids=ids, species=mappings["species"],
                        scores={k: torch.cat(v) for k, v in predictions.items()}), scores_path)
    return {
        subset: {
            "species_derived": finalize_metrics(buckets[subset]),
            "independent": finalize_metrics(independent[subset]),
        }
        for subset in eval_subsets
    }


def save_summary(
    path: Path,
    args: argparse.Namespace,
    best_val_score: float,
    best_val_top1: float,
    best_val_top5: float,
    best_val_missing_mean: float,
    test_metrics: Mapping[str, object],
    model_breakdown: Mapping[str, Mapping[str, float]],
    head_breakdown: Mapping[str, Mapping[str, float]],
    ckpt_dir: Path,
) -> None:
    display_name = fusion_display_name(args)
    if fusion_version_tag(args) == "v26":
        score_guidance_desc = (
            f"gate prior + score distillation "
            f"(teacher={getattr(args, 'score_teacher_mode', 'prior')}, "
            f"weights={getattr(args, 'score_teacher_fixed_weights', '1.0,0.45,0.05')}, "
            f"kl_w={float(getattr(args, 'score_distill_weight', 0.0)):.3f})"
        )
    else:
        score_guidance_desc = "disabled"
    lines = [
        f"# {display_name} Stage A Visual Fusion Probe",
        "",
        "- route: `pretrained O/MSI/SAR encoders -> geo-free balanced multi-level native-token fusion -> temporary visual supervision`",
        "- text_tower_training: `disabled`",
        "- geo_usage: `disabled in Stage A; Stage B remains image-only; independent GeoTextCLIP is fused late`",
        f"- fusion_version: `{fusion_version_tag(args)}`",
        f"- score_guidance: `{score_guidance_desc}`",
        f"- run_name: `{args.run_name}`",
        f"- best_selection_policy: `Top1 + {args.best_top5_weight:.3f} * Top5`",
        f"- best_val_score: `{best_val_score:.2f}`",
        f"- best_val_OMS_species_top1: `{best_val_top1:.2f}`",
        f"- best_val_OMS_species_top5: `{best_val_top5:.2f}`",
        f"- best_val_missing_species_top1_mean: `{best_val_missing_mean:.2f}`",
        f"- checkpoint: `{ckpt_dir / 'best_model.pth'}`",
        f"- use_geo_tokens: `{args.use_geo_tokens}`",
        f"- use_final_geo_fusion: `{args.use_final_geo_fusion}`",
        f"- use_optical_anchor: `{args.use_optical_anchor}`",
        f"- use_global_summary_tokens: `{args.use_global_summary_tokens}`",
        f"- use_pairwise_interaction_tokens: `{args.use_pairwise_interaction_tokens}`",
        f"- use_missing_tokens: `{args.use_missing_tokens}`",
        f"- use_missing_completion: `{args.use_missing_completion}`",
        f"- optical_output_skip: `{args.optical_output_skip}`",
        f"- use_mix_gate: `{args.use_mix_gate}`",
        f"- fixed_bottleneck_mix: `{args.fixed_bottleneck_mix}`",
        f"- use_alignment_adapter: `{args.use_alignment_adapter}`",
        f"- alignment_adapter_scale: `{args.alignment_adapter_scale}`",
        f"- moe_gate_temperature: `{args.moe_gate_temperature}`",
        f"- moe_gate_dropout: `{args.moe_gate_dropout}`",
        f"- visual_ce_weight: `{args.visual_ce_weight}`",
        f"- supcon_weight: `{args.supcon_weight}`",
        f"- aux_subset_train: `{args.aux_subset_train}`",
        f"- subset_gain_weight: `{args.subset_gain_weight}`",
        f"- teacher_kl_weight: `{args.teacher_kl_weight}`",
        f"- aux_subset_weight: `{args.aux_subset_weight}`",
        f"- missing_consistency_weight: `{args.missing_consistency_weight}`",
        f"- species_hierarchy_consistency_weight: `{getattr(args, 'species_hierarchy_consistency_weight', 0.0)}`",
        f"- species_hierarchy_weights: `genus={getattr(args, 'species_hierarchy_genus_weight', 0.0)}, family={getattr(args, 'species_hierarchy_family_weight', 0.0)}, level0={getattr(args, 'species_hierarchy_level0_weight', 0.0)}`",
        "",
        "## Test Metrics",
        "",
    ]
    for subset, group in test_metrics.items():
        lines.extend([
            f"### {subset} Species-Derived",
            "",
            "| Level | Top-1 | Top-5 | Total |",
            "|---|---:|---:|---:|",
        ])
        for level in MODEL_LEVELS:
            m = group["species_derived"][level]
            lines.append(f"| {level} | {m['top1']:.2f} | {m['top5']:.2f} | {int(m['total'])} |")
        lines.append("")
    lines.extend([
        "## Parameter Breakdown",
        "",
        "| Module | Total | Trainable | Trainable Ratio |",
        "|---|---:|---:|---:|",
    ])
    for source in (model_breakdown, head_breakdown):
        for name, stats in source.items():
            lines.append(
                f"| {name} | {int(stats['total']):,} | {int(stats['trainable']):,} | {float(stats['trainable_ratio']):.4f}% |"
            )
    lines.extend([
        "",
        "## Config",
        "",
        "```json",
        json.dumps(vars(args), indent=2, ensure_ascii=False, default=str),
        "```",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("ForestCLIP V25/V26 OCMRF Stage A visual fusion probe")
    p.add_argument("--config", default=None)
    p.add_argument("--output_dir", default=DEFAULT_WARMUP_CKPT_ROOT)
    p.add_argument("--exp_dir", default=DEFAULT_WARMUP_EXP_ROOT)
    p.add_argument("--run_name", default="V25A-OCMRF-CLS-PROBE")
    p.add_argument("--train_csv", default=DEFAULT_TRAIN_CSV)
    p.add_argument("--val_csv", default=DEFAULT_VAL_CSV)
    p.add_argument("--test_csv", default=DEFAULT_TEST_CSV)
    p.add_argument("--opt_image_dir", default=DEFAULT_OPT_IMAGE_DIR)
    p.add_argument("--msi_image_dir", default=DEFAULT_MSI_IMAGE_DIR)
    p.add_argument("--sar_image_dir", default=DEFAULT_SAR_IMAGE_DIR)
    p.add_argument("--label_root", default=DEFAULT_LABEL_ROOT)
    p.add_argument("--species_profile", default=DEFAULT_SPECIES_PROFILE)
    p.add_argument(
        "--encoder_source",
        choices=["pretrained", "purecls_ablation"],
        default="pretrained",
        help="Classification probe default follows V25: pretrained visual backbones. purecls_ablation is diagnostic only.",
    )
    p.add_argument("--optical_purecls_ckpt", default=PURECLS_CKPT["optical"])
    p.add_argument("--msi_purecls_ckpt", default=PURECLS_CKPT["msi"])
    p.add_argument("--sar_purecls_ckpt", default=PURECLS_CKPT["sar"])

    p.add_argument("--epochs", type=int, default=45)
    p.add_argument("--batch_size", type=int, default=48)
    p.add_argument("--lr", type=float, default=1.8e-4)
    p.add_argument("--weight_decay", type=float, default=0.04)
    p.add_argument("--warmup_epochs", type=int, default=3)
    p.add_argument("--early_stopping_patience", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--fp16", action="store_true", default=True)
    p.add_argument("--no_fp16", action="store_false", dest="fp16")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--log_interval", type=int, default=20)
    p.add_argument("--eval_interval", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train_augment", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--aug_rotate90_p", type=float, default=0.5)
    p.add_argument("--aug_hflip_p", type=float, default=0.3)
    p.add_argument("--aug_vflip_p", type=float, default=0.3)
    p.add_argument("--aug_optical_jitter", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--aug_rotate90_optical", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--aug_rotate90_msi", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--aug_rotate90_sar", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--aug_flip_optical", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--aug_flip_msi", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--aug_flip_sar", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--max_train_samples", type=int, default=None)
    p.add_argument("--max_val_samples", type=int, default=None)
    p.add_argument("--max_test_samples", type=int, default=None)

    p.add_argument("--common_dim", type=int, default=512)
    p.add_argument(
        "--optical_resize_to",
        type=int,
        default=None,
        help="Resize optical inputs before encoding; official DINOv3-NIR checkpoints use 224.",
    )
    p.add_argument("--num_fusion_queries", type=int, default=16)
    p.add_argument("--num_layers", type=int, default=2)
    p.add_argument("--num_heads", type=int, default=8)
    p.add_argument("--num_routed_experts", type=int, default=5)
    p.add_argument("--token_budget_optical", type=int, default=None)
    p.add_argument("--token_budget_msi", type=int, default=None)
    p.add_argument("--token_budget_sar", type=int, default=None)
    p.add_argument("--use_multilevel_tokens", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--mid_token_budget_optical", type=int, default=12)
    p.add_argument("--early_token_budget_msi", type=int, default=16)
    p.add_argument("--mid_token_budget_msi", type=int, default=8)
    p.add_argument("--mid_token_budget_sar", type=int, default=9)
    p.add_argument("--early_token_scale_init", type=float, default=0.35)
    p.add_argument("--mid_token_scale_init", type=float, default=0.45)
    p.add_argument("--dropout", type=float, default=0.12)
    p.add_argument("--no_moe", action="store_true")
    p.add_argument("--moe_gate_temperature", type=float, default=1.4)
    p.add_argument("--moe_gate_dropout", type=float, default=0.05)
    p.add_argument("--use_global_summary_tokens", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use_pairwise_interaction_tokens", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use_missing_tokens", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--use_missing_completion", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--head_type", default="cosine", choices=["cosine", "native"])
    p.add_argument("--use_optical_anchor", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--fusion_center",
        default="balanced_bottleneck",
        choices=["optical_carrier", "balanced_bottleneck"],
        help="balanced_bottleneck is the V25/V26 mainline; optical_carrier is a conservative ablation.",
    )
    p.add_argument("--anchor_residual_init", type=float, default=0.20)
    p.add_argument("--anchor_residual_max", type=float, default=0.60)
    p.add_argument("--anchor_optical_bias", type=float, default=1.8)
    p.add_argument("--anchor_msi_bias", type=float, default=0.30)
    p.add_argument("--anchor_sar_bias", type=float, default=-0.25)
    p.add_argument("--use_complementarity_pairwise_gate", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--pairwise_gate_min_scale", type=float, default=0.15)
    p.add_argument("--pairwise_gate_max_scale", type=float, default=1.35)
    p.add_argument("--use_mask_conditioned_residual", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--single_residual_max", type=float, default=0.28)
    p.add_argument("--two_residual_max", type=float, default=0.55)
    p.add_argument("--full_residual_max", type=float, default=0.80)
    p.add_argument("--disable_geo", action="store_true", default=False)
    p.add_argument("--use_geo_tokens", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--use_final_geo_fusion", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--geo_residual_scale_max", type=float, default=0.10)
    p.add_argument("--image_geo_fusion_mode", default="ggt_concat", choices=["ggt_concat", "residual"])
    p.add_argument("--modality_dropout_p", type=float, default=0.0)
    p.add_argument("--double_drop_p", type=float, default=0.0)
    p.add_argument("--ensure_at_least", type=int, default=3)
    p.add_argument("--modality_mask_policy", choices=["bernoulli", "balanced_subsets"], default="bernoulli")
    p.add_argument("--full_modality_probability", type=float, default=0.50)

    p.add_argument("--label_smoothing", type=float, default=0.06)
    p.add_argument(
        "--visual_ce_weight",
        type=float,
        default=1.0,
        help=(
            "Weight for temporary hierarchy/prototype CE in Stage A. "
            "Use <1 for representation-first metric fusion; keep 1 for "
            "classification-probe diagnostics."
        ),
    )
    p.add_argument("--species_loss_weight", type=float, default=1.0)
    p.add_argument("--genus_loss_weight", type=float, default=0.30)
    p.add_argument("--family_loss_weight", type=float, default=0.18)
    p.add_argument("--level0_loss_weight", type=float, default=0.05)
    p.add_argument("--entropy_weight", type=float, default=0.08)
    p.add_argument("--supcon_weight", type=float, default=0.06)
    p.add_argument("--supcon_temperature", type=float, default=0.18)
    p.add_argument("--best_top5_weight", type=float, default=0.15)
    p.add_argument("--best_missing_weight", type=float, default=0.0)
    p.add_argument("--minimum_val_oms_top1", type=float, default=0.0)
    p.add_argument("--val_eval_subsets", default="OMS")
    p.add_argument(
        "--final_eval_subsets",
        default="OMS,OM,OS,MS,O,M,S",
        help="Subset list used once after loading the best checkpoint. Keep val_eval_subsets small for fast training.",
    )
    p.add_argument("--cosine_aux_weight", type=float, default=0.0)
    p.add_argument("--teacher_kl_weight", type=float, default=0.0)
    p.add_argument("--teacher_kl_temperature", type=float, default=2.0)
    p.add_argument("--teacher_modality", default="optical", choices=["optical", "msi", "sar"])
    p.add_argument("--anchor_feature_weight", type=float, default=0.0)
    p.add_argument(
        "--group_query_aux_weight",
        type=float,
        default=0.0,
        help="Small hierarchy CE on O/M/S dedicated query pools; keeps modality-preserving reads trainable.",
    )
    p.add_argument("--group_query_aux_final_weight", type=float, default=None)
    p.add_argument("--group_query_aux_decay_start_epoch", type=int, default=0)
    p.add_argument("--group_query_aux_decay_epochs", type=int, default=0)
    p.add_argument("--aux_subset_weight", type=float, default=0.0)
    p.add_argument("--aux_subset_final_weight", type=float, default=None)
    p.add_argument("--aux_subset_decay_start_epoch", type=int, default=0)
    p.add_argument("--aux_subset_decay_epochs", type=int, default=0)
    p.add_argument("--aux_subset_train", default="O,OM,OS")
    p.add_argument("--subset_gain_weight", type=float, default=0.0)
    p.add_argument("--subset_gain_start_epoch", type=int, default=0)
    p.add_argument("--subset_gain_final_weight", type=float, default=None)
    p.add_argument("--subset_gain_decay_start_epoch", type=int, default=0)
    p.add_argument("--subset_gain_decay_epochs", type=int, default=0)
    p.add_argument("--subset_gain_margin", type=float, default=0.05)
    p.add_argument("--subset_gain_levels", default="species")
    p.add_argument("--subset_gain_uncertain_boost", type=float, default=0.0)
    p.add_argument("--subset_gain_uncertain_margin", type=float, default=0.12)
    p.add_argument("--subset_gain_uncertain_temperature", type=float, default=0.05)
    p.add_argument("--missing_consistency_weight", type=float, default=0.0)
    p.add_argument("--species_hierarchy_consistency_weight", type=float, default=0.0)
    p.add_argument("--species_hierarchy_genus_weight", type=float, default=0.55)
    p.add_argument("--species_hierarchy_family_weight", type=float, default=0.35)
    p.add_argument("--species_hierarchy_level0_weight", type=float, default=0.10)
    p.add_argument("--encoder_unfreeze_policy", default="none", choices=["none", "heads", "adapters", "last", "last_and_adapters", "keywords_only", "all"])
    p.add_argument("--encoder_unfreeze_epoch", type=int, default=999)
    p.add_argument("--encoder_refreeze_epoch", type=int, default=0)
    p.add_argument("--encoder_lr", type=float, default=6e-6)
    p.add_argument("--encoder_weight_decay", type=float, default=0.02)
    p.add_argument("--encoder_unfreeze_modalities", default="optical,msi,sar")
    p.add_argument("--encoder_train_keywords", default="")
    p.add_argument("--optical_encoder_unfreeze_policy", default="")
    p.add_argument("--msi_encoder_unfreeze_policy", default="")
    p.add_argument("--sar_encoder_unfreeze_policy", default="")
    p.add_argument("--optical_encoder_train_keywords", default="")
    p.add_argument("--msi_encoder_train_keywords", default="")
    p.add_argument("--sar_encoder_train_keywords", default="")
    p.add_argument("--optical_encoder_lr", type=float, default=None)
    p.add_argument("--msi_encoder_lr", type=float, default=None)
    p.add_argument("--sar_encoder_lr", type=float, default=None)
    p.add_argument("--freeze_encoder_norm_stats", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--detach_aux_subset_encoder_features", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--encoder_use_geo", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--resume", default=None)
    p.add_argument(
        "--init_checkpoint",
        default=None,
        help="Initialize model/encoders/head only; optimizer, epoch, and best-score state start fresh.",
    )
    p.add_argument("--fusion_model_version", default="v25", choices=["v25", "v26"])
    p.add_argument("--score_guidance_enabled", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--score_guidance_strength", type=float, default=0.0)
    p.add_argument("--score_guidance_floor", type=float, default=0.0)
    p.add_argument("--score_guidance_level", default="species", choices=MODEL_LEVELS)
    p.add_argument("--score_prior_temperature", type=float, default=0.35)
    p.add_argument(
        "--score_teacher_mode",
        choices=["prior", "fixed_weighted_logit", "fixed_prior_mix", "fixed_weighted_logit_prior_mix"],
        default="prior",
    )
    p.add_argument("--score_teacher_fixed_weights", type=str, default="1.0,0.45,0.05")
    p.add_argument("--score_teacher_prior_mix", type=float, default=0.0)
    p.add_argument("--score_guided_pool_strength", type=float, default=0.0)
    p.add_argument("--use_grouped_bottleneck", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--grouped_queries_optical", type=int, default=6)
    p.add_argument("--grouped_queries_msi", type=int, default=4)
    p.add_argument("--grouped_queries_sar", type=int, default=2)
    p.add_argument("--grouped_queries_cross", type=int, default=4)
    p.add_argument("--optical_output_skip", type=float, default=0.0)
    p.add_argument("--use_mix_gate", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--fixed_bottleneck_mix", type=float, default=0.75)
    p.add_argument("--use_alignment_adapter", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--alignment_adapter_scale", type=float, default=0.0)
    p.add_argument("--score_teacher_source", default="none", choices=["none", "purecls"])
    p.add_argument("--score_teacher_use_geo", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--score_distill_weight", type=float, default=0.0)
    p.add_argument("--score_distill_temperature", type=float, default=2.0)
    p.add_argument(
        "--mask_images_on_dropout",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="If false, keep source images loaded while modality_mask simulates missing modalities.",
    )
    p.add_argument(
        "--protect_optical_dropout",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="If true, modality dropout only affects MSI/SAR and keeps the optical anchor present.",
    )
    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    cfg = load_yaml_config(args.config)
    args = apply_config_defaults(args, cfg, parser)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    sync_fusion_dataset_label_root(args.label_root)
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    run_dir = Path(args.exp_dir) / args.run_name / f"{ts}_{args.run_name}"
    ckpt_dir = Path(args.output_dir) / args.run_name / f"{ts}_{args.run_name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    print(f"Run dir: {run_dir}")
    print(f"Checkpoint dir: {ckpt_dir}")

    with open(run_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False, default=str)

    print("\n[1/5] Loading data...")
    train_loader, val_loader, test_loader = make_dataloaders(args)
    print(f"  Train batches={len(train_loader)}, Val batches={len(val_loader)}, Test batches={len(test_loader)}")
    expected_test_samples = int(getattr(args, "expected_test_samples", 0) or 0)
    if expected_test_samples and len(test_loader.dataset) != expected_test_samples:
        raise RuntimeError(
            f"Formal test manifest mismatch: expected {expected_test_samples} samples, "
            f"got {len(test_loader.dataset)} from {args.test_csv}."
        )

    species_profiles = load_species_profiles(args.species_profile)
    with open(args.train_csv, newline="", encoding="utf-8-sig") as f:
        train_rows = enrich_rows(list(csv.DictReader(f)), species_profiles)
    mappings = build_label_mappings_from_rows(train_rows)
    hierarchy_maps = build_species_hierarchy_maps(train_rows, mappings, device)
    print(
        f"  Classes: level0={len(mappings['level0'])}, family={len(mappings['family'])}, "
        f"genus={len(mappings['genus'])}, species={len(mappings['species'])}"
    )

    print(f"\n[2/5] Building visual encoders (source={args.encoder_source})...")
    if args.encoder_source == "pretrained":
        encoders = build_pretrained_visual_encoders(
            device,
            num_classes={level: len(mappings[level]) for level in MODEL_LEVELS},
        )
    else:
        encoders = build_purecls_encoders(
            device,
            num_classes={level: len(mappings[level]) for level in MODEL_LEVELS},
            purecls_ckpt_paths={
                "optical": args.optical_purecls_ckpt,
                "msi": args.msi_purecls_ckpt,
                "sar": args.sar_purecls_ckpt,
            },
            target_label_mappings=mappings,
        )
    score_teacher_encoders = None
    if args.score_guidance_enabled and args.score_teacher_source == "purecls":
        print("  Building frozen PureCLS score teacher encoders for V26 Stage A guidance...")
        score_teacher_encoders = build_purecls_encoders(
            device,
            num_classes={level: len(mappings[level]) for level in MODEL_LEVELS},
            purecls_ckpt_paths={
                "optical": args.optical_purecls_ckpt,
                "msi": args.msi_purecls_ckpt,
                "sar": args.sar_purecls_ckpt,
            },
            target_label_mappings=mappings,
        )
    encoder_trainability = set_stagea_encoder_trainability(encoders, args, epoch=-1, force=False)
    print("  Initial encoder trainability:")
    for mod, stats in encoder_trainability.items():
        print(f"    {mod}: trainable={int(stats['trainable']):,}/{int(stats['total']):,} ({stats['trainable_ratio']:.4f}%)")

    print(f"\n[3/5] Building {args.fusion_model_version.upper()} OCMRF visual fusion + Stage A heads...")
    model = build_visual_model(args, device)
    class_counts = {level: len(mappings[level]) for level in MODEL_LEVELS}
    if args.head_type == "cosine":
        head = VisualCosineHierarchyHead(class_counts, dim=args.common_dim).to(device)
    else:
        head = HierarchyHeads(
            feature_dim=args.common_dim,
            num_level0=len(mappings["level0"]),
            num_family=len(mappings["family"]),
            num_genus=len(mappings["genus"]),
            num_species=len(mappings["species"]),
        ).to(device)
    cosine_head = (
        VisualCosineHierarchyHead(class_counts, dim=args.common_dim).to(device)
        if args.cosine_aux_weight > 0 and args.head_type != "cosine"
        else None
    )
    model_breakdown = model.parameter_breakdown()
    head_total = sum(p.numel() for p in head.parameters())
    head_trainable = sum(p.numel() for p in head.parameters() if p.requires_grad)
    head_breakdown = {
        f"visual_{args.head_type}_head": {
            "total": head_total,
            "trainable": head_trainable,
            "trainable_ratio": round(100.0 * head_trainable / max(head_total, 1), 4),
        }
    }
    if cosine_head is not None:
        head_breakdown.update(cosine_head.parameter_breakdown())
    print(f"  {args.fusion_model_version.upper()} trainable params: {model_breakdown['total']['trainable']:,}")
    print(f"  Head trainable params: {sum(v['trainable'] for v in head_breakdown.values()):,}")

    fusion_params = [p for p in model.parameters() if p.requires_grad] + list(head.parameters())
    if cosine_head is not None:
        fusion_params += list(cosine_head.parameters())
    encoder_groups = []
    for mod, enc in encoders.items():
        mod_lr = getattr(args, f"{mod}_encoder_lr", None)
        encoder_groups.append({
            "params": list(enc.parameters()),
            "lr": float(mod_lr) if mod_lr is not None else args.encoder_lr,
            "weight_decay": args.encoder_weight_decay,
            "name": f"{mod}_encoder_partial",
        })
    optimizer = AdamW(
        [
            {"params": fusion_params, "lr": args.lr, "weight_decay": args.weight_decay, "name": "fusion_head"},
            *encoder_groups,
        ]
    )
    steps_per_epoch = math.ceil(len(train_loader) / max(args.grad_accum, 1))
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = max(1, args.warmup_epochs * steps_per_epoch)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return max((step + 1) / warmup_steps, 1e-3)
        progress = min((step - warmup_steps) / max(total_steps - warmup_steps, 1), 1.0)
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = GradScaler("cuda", enabled=args.fp16 and device.type == "cuda")

    start_epoch = 0
    best_val = -1.0
    best_val_top1 = 0.0
    best_val_top5 = 0.0
    best_val_missing_mean = 0.0
    best_metrics = None
    if args.init_checkpoint:
        print(f"  Initializing Stage A from {args.init_checkpoint}")
        checkpoint = torch.load(args.init_checkpoint, map_location=device, weights_only=False)
        model_message = model.load_state_dict(checkpoint["model_state_dict"], strict=False)
        invalid_model_missing = [
            key for key in model_message.missing_keys
            if not key.startswith("missing_adapter.")
        ]
        if invalid_model_missing or model_message.unexpected_keys:
            raise RuntimeError(
                f"Stage-A init model mismatch: missing={invalid_model_missing}, "
                f"unexpected={model_message.unexpected_keys}"
            )
        if isinstance(checkpoint.get("encoder_state_dicts"), Mapping):
            for mod, state in checkpoint["encoder_state_dicts"].items():
                if mod in encoders and isinstance(state, Mapping):
                    encoders[mod].load_state_dict(state, strict=True)
        head_message = head.load_state_dict(checkpoint["head_state_dict"], strict=False)
        invalid_missing = [key for key in head_message.missing_keys if not key.startswith("missing_delta.")]
        if invalid_missing or head_message.unexpected_keys:
            raise RuntimeError(
                f"Stage-A init head mismatch: missing={invalid_missing}, "
                f"unexpected={head_message.unexpected_keys}"
            )
        if hasattr(head, "initialize_missing_head_from_full"):
            head.initialize_missing_head_from_full()
        if cosine_head is not None and checkpoint.get("cosine_head_state_dict") is not None:
            cosine_head.load_state_dict(checkpoint["cosine_head_state_dict"], strict=True)
    if args.resume:
        print(f"  Resuming from {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        if isinstance(ckpt.get("encoder_state_dicts"), Mapping):
            for mod, state in ckpt["encoder_state_dicts"].items():
                if mod in encoders and isinstance(state, Mapping):
                    encoders[mod].load_state_dict(state, strict=False)
        head.load_state_dict(ckpt["head_state_dict"], strict=False)
        if cosine_head is not None and ckpt.get("cosine_head_state_dict") is not None:
            cosine_head.load_state_dict(ckpt["cosine_head_state_dict"], strict=False)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if ckpt.get("scheduler_state_dict"):
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if ckpt.get("scaler_state_dict"):
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0))
        best_val = float(ckpt.get("best_val", -1.0))
        best_val_top1 = float(ckpt.get("best_val_top1", best_val if best_val > 0 else 0.0))
        best_val_top5 = float(ckpt.get("best_val_top5", 0.0))
        best_val_missing_mean = float(ckpt.get("best_val_missing_mean", 0.0))

    print("\n[4/5] Training visual warmup...")
    patience = 0
    history: List[Dict[str, object]] = []
    last_encoder_signature = None
    for epoch in range(start_epoch, args.epochs):
        print(f"\n--- Epoch {epoch + 1}/{args.epochs} ---")
        encoder_trainability = set_stagea_encoder_trainability(encoders, args, epoch=epoch)
        encoder_signature = tuple((mod, int(stats["trainable"])) for mod, stats in encoder_trainability.items())
        if encoder_signature != last_encoder_signature:
            print("  Encoder trainability phase:")
            for mod, stats in encoder_trainability.items():
                print(
                    f"    {mod}: trainable={int(stats['trainable']):,}/"
                    f"{int(stats['total']):,} ({stats['trainable_ratio']:.4f}%)"
                )
            last_encoder_signature = encoder_signature
        losses = train_epoch(
            model,
            head,
            cosine_head,
            encoders,
            score_teacher_encoders,
            train_loader,
            optimizer,
            scaler,
            scheduler,
            mappings,
            hierarchy_maps,
            device,
            args,
            epoch=epoch,
        )
        print(
            f"  Train: total={losses['total']:.4f} sp={losses['species']:.4f} "
            f"g={losses['genus']:.4f} f={losses['family']:.4f} "
            f"cos={losses['cosine']:.4f} sup={losses['supcon']:.4f} tea={losses['teacher']:.4f} "
            f"sg={losses['score_guidance']:.4f} anc={losses['anchor']:.4f} "
            f"gq={losses['group_query_aux']:.4f} aux={losses['aux_subset']:.4f} "
            f"gain={losses['subset_gain']:.4f} "
            f"shc={losses.get('species_hierarchy_consistency', 0.0):.4f} "
            f"ent={losses['entropy']:.4f}"
        )

        do_eval = ((epoch + 1) % args.eval_interval == 0) or (epoch == args.epochs - 1)
        if not do_eval:
            continue
        val_subsets = [s.strip() for s in str(args.val_eval_subsets).split(",") if s.strip()]
        if "OMS" not in val_subsets:
            val_subsets = ["OMS"] + val_subsets
        val_metrics = evaluate_visual(
            model,
            head,
            encoders,
            score_teacher_encoders,
            val_loader,
            mappings,
            hierarchy_maps,
            device,
            head_type=args.head_type,
            subsets=val_subsets,
            score_prior_temperature=args.score_prior_temperature,
        )
        val_sp = float(val_metrics["OMS"]["species_derived"]["species"]["top1"])
        val_sp5 = float(val_metrics["OMS"]["species_derived"]["species"]["top5"])
        missing_top1 = [
            float(val_metrics[subset]["species_derived"]["species"]["top1"])
            for subset in val_subsets
            if subset != "OMS" and subset in val_metrics
        ]
        val_missing_mean = float(sum(missing_top1) / len(missing_top1)) if missing_top1 else 0.0
        val_score = (
            val_sp
            + float(args.best_top5_weight) * val_sp5
            + float(args.best_missing_weight) * val_missing_mean
        )
        print(
            f"  Val OMS species-derived: Top1={val_sp:.2f}% Top5={val_sp5:.2f}% "
            f"MissingMean={val_missing_mean:.2f}% "
            f"Score={val_score:.2f} "
            f"(Top1 + {args.best_top5_weight:.3f}*Top5 + {args.best_missing_weight:.3f}*MissingMean)"
        )
        history.append({"epoch": epoch + 1, "losses": losses, "val_metrics": val_metrics})
        if val_score > best_val:
            best_val = val_score
            best_val_top1 = val_sp
            best_val_top5 = val_sp5
            best_val_missing_mean = val_missing_mean
            best_metrics = val_metrics
            patience = 0
            torch.save(
                {
                    "stage": fusion_stage_name(args),
                    "model": fusion_display_name(args),
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "encoder_state_dicts": {mod: enc.state_dict() for mod, enc in encoders.items()},
                    "encoder_trainability": encoder_trainability,
                    "head_state_dict": head.state_dict(),
                    "cosine_head_state_dict": cosine_head.state_dict() if cosine_head is not None else None,
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                    "best_val": best_val,
                    "best_val_score": best_val,
                    "best_val_top1": best_val_top1,
                    "best_val_top5": best_val_top5,
                    "best_val_missing_mean": best_val_missing_mean,
                    "best_score_policy": f"top1_plus_{args.best_top5_weight}_top5",
                    "val_metrics": val_metrics,
                    "mappings": mappings,
                    "hierarchy_maps": {k: v.detach().cpu() for k, v in hierarchy_maps.items()},
                    "config": vars(args),
                },
                ckpt_dir / "best_model.pth",
            )
            print(
                f"  New best saved: {ckpt_dir / 'best_model.pth'} "
                f"(score={best_val:.2f}, top1={best_val_top1:.2f}, "
                f"top5={best_val_top5:.2f}, missing_mean={best_val_missing_mean:.2f})"
            )
        else:
            patience += 1
            if patience >= args.early_stopping_patience:
                print(f"  Early stopping at epoch {epoch + 1}")
                break

    print("\n[5/5] Final test...")
    best_path = ckpt_dir / "best_model.pth"
    if not best_path.exists():
        raise RuntimeError(
            "Training did not produce a validation checkpoint; refusing to run final test."
        )
    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    if isinstance(ckpt.get("encoder_state_dicts"), Mapping):
        for mod, state in ckpt["encoder_state_dicts"].items():
            if mod in encoders and isinstance(state, Mapping):
                encoders[mod].load_state_dict(state, strict=False)
    head.load_state_dict(ckpt["head_state_dict"], strict=False)
    if cosine_head is not None and ckpt.get("cosine_head_state_dict") is not None:
        cosine_head.load_state_dict(ckpt["cosine_head_state_dict"], strict=False)
    final_subsets = [s.strip() for s in str(args.final_eval_subsets).split(",") if s.strip()]
    if not final_subsets:
        final_subsets = list(SUBSETS.keys())
    test_metrics = evaluate_visual(
        model,
        head,
        encoders,
        score_teacher_encoders,
        test_loader,
        mappings,
        hierarchy_maps,
        device,
        head_type=args.head_type,
        subsets=final_subsets,
        scores_path=run_dir / "test_scores.pt" if getattr(args, "save_test_scores", False) else None,
        score_prior_temperature=args.score_prior_temperature,
    )
    for subset, group in test_metrics.items():
        m = group["species_derived"]["species"]
        print(f"  [{subset}] species-derived Top1={m['top1']:.2f}% Top5={m['top5']:.2f}% n={m['total']}")

    result = {
        "run_name": args.run_name,
        "timestamp": ts,
        "stage": fusion_stage_name(args),
        "model": fusion_display_name(args),
        "fusion_version": fusion_version_tag(args),
        "metric_policy": "visual cosine species logits; hierarchy metrics derived from species logits; independent hierarchy logits also saved",
        "best_val": best_val,
        "best_val_score": best_val,
        "best_val_top1": best_val_top1,
        "best_val_top5": best_val_top5,
        "best_val_missing_mean": best_val_missing_mean,
        "best_score_policy": f"top1_plus_{args.best_top5_weight}_top5",
        "best_val_metrics": best_metrics,
        "test_metrics": test_metrics,
        "history": history,
        "parameter_breakdown": {"model": model_breakdown, "head": head_breakdown},
        "encoder_parameter_breakdown": encoder_parameter_breakdown(encoders),
        "checkpoint": str(best_path),
        "config": vars(args),
    }
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, default=str)
    save_summary(
        run_dir / "summary.md",
        args,
        best_val,
        best_val_top1,
        best_val_top5,
        best_val_missing_mean,
        test_metrics,
        model_breakdown,
        head_breakdown,
        ckpt_dir,
    )
    print(f"Results saved to {run_dir / 'metrics.json'}")
    print(f"Summary saved to {run_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
