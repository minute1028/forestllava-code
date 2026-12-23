"""Shared training implementation for the ForestFusion semantic-alignment stage."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import random
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple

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
logging.getLogger("rasterio").setLevel(logging.ERROR)

from forest_clip.data.forest_tif_dataset import DEFAULT_AUX_FIELDS, _read_json  # noqa: E402
from forest_clip.data.species_profiles import enrich_text_item, load_species_profiles  # noqa: E402
from forest_clip.model.fusion.shared_fusion import MODALITIES  # noqa: E402
from forest_clip.model.fusion.visual_ocmrf_v25 import ForestCLIPOCMRFV25  # noqa: E402
from forest_clip.model.fusion.visual_ocmrf_v25 import score_prior_from_logits  # noqa: E402
from forest_clip.model.fusion.visual_ocmrf_v26 import ForestCLIPOCMRFV26  # noqa: E402
from forest_clip.model.semclip.single_modal_semclip import MultiPositiveInfoNCELoss  # noqa: E402
from forest_clip.model.text.class_prototype_bank import (  # noqa: E402
    MODEL_LEVELS,
)
from forest_clip.data.forest_fusion_dataset import (  # noqa: E402
    ForestFusionDataset,
    collate_fn,
    build_label_mappings_from_rows,
    build_species_hierarchy_maps,
    move_row_keys,
)
import forest_clip.data.forest_fusion_dataset as fusion_data  # noqa: E402
from forest_clip.data.forest_fusion_dataset import (  # noqa: E402
    DEFAULT_OPT_IMAGE_DIR,
    DEFAULT_MSI_IMAGE_DIR,
    DEFAULT_SAR_IMAGE_DIR,
    DEFAULT_LABEL_ROOT,
    DEFAULT_TRAIN_CSV,
    DEFAULT_VAL_CSV,
    DEFAULT_TEST_CSV,
    DEFAULT_GGT_CKPT,
)
from forest_clip.train.fusion.visual_encoder_loading import (  # noqa: E402
    DEFAULT_OPTICAL_CKPT as DEFAULT_SCORE_OPTICAL_CKPT,
    DEFAULT_MSI_CKPT as DEFAULT_SCORE_MSI_CKPT,
    DEFAULT_SAR_CKPT as DEFAULT_SCORE_SAR_CKPT,
)
from forest_clip.train.fusion.score_evidence_training import (  # noqa: E402
    collect_or_load_split_logits,
    native_logit_batch_sizes,
)
from forest_clip.train.semclip.train_single_modal_semclip import (  # noqa: E402
    DEFAULT_IMAGE_ROOT as DEFAULT_SEMCLIP_IMAGE_ROOT,
    DEFAULT_LABEL_ROOT as DEFAULT_SEMCLIP_LABEL_ROOT,
    build_label_mappings as build_semclip_label_mappings,
    build_species_hierarchy_maps as build_semclip_species_hierarchy_maps,
    build_text_queries as build_semclip_text_queries,
)
from forest_clip.train.fusion.visual_encoder_loading import _dataset as semclip_dataset  # noqa: E402
from forest_clip.train.fusion.formal_semclip_native import build_image_encoder_from_checkpoint  # noqa: E402
from forest_clip.model.encoder_geo_mlp import EncoderGeoMLP  # noqa: E402

# Default paths.
DEFAULT_CLIP_MODEL = "artifacts/pretrained/CLIP/clip-vit-base-patch16"
DEFAULT_DINOV3_VITL16_DIR = "artifacts/pretrained/DINOv3/timm-vit_large_patch16_dinov3.sat493m"
DEFAULT_SPECIES_PROFILE = "data/forestllava_dataset/标签/species_profiles_50.json"
DEFAULT_CKPT_ROOT = "artifacts/checkpoints/forestclip_fusion/v25_ocmrf_50species"
DEFAULT_EXP_ROOT = "outputs/experiments/forestclip/v25_ocmrf_50species"
ENCODER_SOURCE_POLICY = (
    "v25_balanced_multiscale_residual_fusion; "
    "pretrained O/M/S visual encoders are fused before text/geo alignment; "
    "O/MSI/SAR exchange local, global and pairwise evidence before one shared "
    "image-side geo/text alignment; "
    "GGT-style 27Geo is applied on the image side like single-modal SemCLIP."
)
CSV_LEVELS = ["level0", "level1_family", "level2_genus", "level3_species"]
MODEL_TO_CSV = dict(zip(MODEL_LEVELS, CSV_LEVELS))
SUBSETS = {
    "OMS": (1, 1, 1),
    "OM": (1, 1, 0),
    "OS": (1, 0, 1),
    "MS": (0, 1, 1),
    "O": (1, 0, 0),
    "M": (0, 1, 0),
    "S": (0, 0, 1),
}
GROUP_QUERY_NAMES = ("optical", "msi", "sar", "cross")


class StageBCEAuxHead(nn.Module):
    """Frozen Stage-A cosine probe reused as a decaying Stage-B regularizer."""

    def __init__(
        self,
        class_counts: Mapping[str, int],
        dim: int = 512,
        init_temperature: float = 0.07,
    ) -> None:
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


def fusion_version_tag(args: argparse.Namespace) -> str:
    """Return normalized OCMRF version tag used in metrics and summaries."""
    return str(getattr(args, "fusion_model_version", "v25") or "v25").lower()


def fusion_display_name(args: argparse.Namespace) -> str:
    """Version-aware model name for result files."""
    tag = fusion_version_tag(args)
    if tag == "v27":
        return "ForestCLIP-OCMRF-V27-GeoAlignedGroupedScoreGuided"
    if tag == "v26":
        return "ForestCLIP-OCMRF-V26-ScoreGuided"
    return "ForestCLIP-OCMRF-V25"


def fusion_stage_name(args: argparse.Namespace) -> str:
    """Version-aware formal CLIP stage identifier."""
    tag = fusion_version_tag(args)
    if tag == "v27":
        return "v27_grouped_semclip_scoreguided_fullclip_geoggt"
    if tag == "v26":
        return "v26_ocmrf_scoreguided_fullclip_geoggt"
    return "v25_ocmrf_fullclip_geoggt"


def validate_fusion_run_config(args: argparse.Namespace) -> None:
    """Fail fast on config combinations that silently break V26/V27 claims."""
    common_dim = int(getattr(args, "common_dim", 512))
    num_heads = int(getattr(args, "num_heads", 8))
    if common_dim % max(num_heads, 1) != 0:
        raise ValueError(f"common_dim={common_dim} must be divisible by num_heads={num_heads}")
    tag = fusion_version_tag(args)
    if tag == "v27":
        if getattr(args, "encoder_source", "") != "semclip_image":
            raise ValueError("V27 requires encoder_source=semclip_image for pre-aligned O/M/S features.")
        if not bool(getattr(args, "encoder_use_geo", False)):
            raise ValueError("V27 requires encoder_use_geo=true so geo is applied before grouped fusion.")
        if not bool(getattr(args, "use_grouped_bottleneck", False)):
            raise ValueError("V27 requires use_grouped_bottleneck=true.")
    if bool(getattr(args, "use_grouped_bottleneck", False)):
        query_sum = (
            int(getattr(args, "grouped_queries_optical", 0))
            + int(getattr(args, "grouped_queries_msi", 0))
            + int(getattr(args, "grouped_queries_sar", 0))
            + int(getattr(args, "grouped_queries_cross", 0))
        )
        if query_sum != int(getattr(args, "num_fusion_queries", 0)):
            raise ValueError(
                "Grouped query counts must sum to num_fusion_queries: "
                f"{query_sum} != {getattr(args, 'num_fusion_queries', None)}"
            )
    if tag in {"v26", "v27"} and bool(getattr(args, "score_guidance_enabled", False)):
        if str(getattr(args, "score_teacher_mode", "prior")) not in {
            "prior",
            "fixed_weighted_logit",
            "fixed_prior_mix",
            "fixed_weighted_logit_prior_mix",
        }:
            raise ValueError(f"Unsupported score_teacher_mode={args.score_teacher_mode}")
        if bool(getattr(args, "score_residual_enabled", False)):
            print("  [WARN] score_residual_enabled=true: this is a hybrid/deployment ablation, not clean feature fusion.")
        if float(getattr(args, "score_residual_ce_weight", 0.0)) > 0.0:
            raise ValueError(
                "V26/V27 score_residual is eval/test calibration only. "
                "Keep score_residual_ce_weight=0.0 so the fused feature cannot learn to rely on residual logits."
            )
    if tag in {"v26", "v27"} and float(getattr(args, "score_residual_ce_weight", 0.0)) > 0.0:
        raise ValueError(
            "V26/V27 score_residual is eval/test calibration only. "
            "Keep score_residual_ce_weight=0.0 so the fused feature cannot learn to rely on residual logits."
        )


# Default stage-1 / stage-3 checkpoint paths used by optional fusion settings.
PURECLS_CKPT = {
    "optical": "artifacts/checkpoints/forestclip_optical/seed42/best_model.pth",
    "msi": "artifacts/checkpoints/forestclip_msi/seed42/best_model.pth",
    "sar": "artifacts/checkpoints/forestclip_sar/seed42/best_model.pth",
}

# Single-modal SemCLIP checkpoint used by optional context and score-guidance settings.
OPTICAL_SEMCLIP_CKPT = (
    "artifacts/checkpoints/forestclip_semclip/seed42/optical/best_model.pth"
)


class ScoreLogitLookup:
    """Lookup frozen O/M/S SemCLIP logits by sample_id for V26 guidance."""

    def __init__(self, data: Mapping[str, object], class_reorder: Optional[torch.Tensor] = None):
        sample_ids = [str(x) for x in data.get("sample_ids", [])]
        logits = data.get("logits", {})
        if not sample_ids or not isinstance(logits, Mapping):
            raise ValueError("Invalid score guidance cache: missing sample_ids/logits")
        self.index = {sid: i for i, sid in enumerate(sample_ids)}
        if class_reorder is not None:
            class_reorder = class_reorder.detach().cpu().long()
        self.logits = {
            mod: (
                value.float().index_select(1, class_reorder)
                if class_reorder is not None
                else value.float()
            )
            for mod, value in logits.items()
            if mod in MODALITIES and isinstance(value, torch.Tensor)
        }
        missing = [mod for mod in MODALITIES if mod not in self.logits]
        if missing:
            raise ValueError(f"Score guidance cache missing modalities: {missing}")

    def batch_logits(
        self,
        rows: List[Mapping[str, object]],
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        indices = []
        for row in rows:
            sid = str(row.get("sample_id", "")).strip()
            if sid not in self.index:
                raise KeyError(f"sample_id not found in score guidance cache: {sid}")
            indices.append(self.index[sid])
        idx = torch.tensor(indices, dtype=torch.long)
        return {mod: tensor.index_select(0, idx).to(device) for mod, tensor in self.logits.items()}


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


def _score_residual_values(
    teacher_logits: torch.Tensor,
    *,
    mode: str = "logprob",
    temperature: float = 0.75,
) -> torch.Tensor:
    """Convert frozen single-modal score logits into a residual calibration map."""
    mode = str(mode or "none").lower()
    if mode == "none":
        return torch.zeros_like(teacher_logits.float())
    scaled = teacher_logits.float() / float(max(temperature, 1e-3))
    if mode == "logprob":
        return F.log_softmax(scaled, dim=-1)
    if mode == "prob_centered":
        probs = F.softmax(scaled, dim=-1)
        return probs - probs.mean(dim=-1, keepdim=True)
    if mode == "zscore":
        return (scaled - scaled.mean(dim=-1, keepdim=True)) / scaled.std(dim=-1, keepdim=True).clamp_min(1e-6)
    raise ValueError(f"Unsupported score_residual_mode={mode!r}")


def _score_residual_confidence_gate(
    teacher_logits: torch.Tensor,
    *,
    temperature: float = 0.75,
    entropy_center: float = 0.72,
    entropy_width: float = 0.12,
    margin_center: float = 0.035,
    margin_width: float = 0.020,
    min_gate: float = 0.25,
) -> torch.Tensor:
    """Sample-wise reliability gate for frozen score residual calibration.

    The gate is high when the teacher distribution is low-entropy and has a
    clear top-1/top-2 margin, and falls back to a small floor when the teacher
    is uncertain.  Values are detached because this path is calibration, not a
    learnable objective.
    """
    scaled = teacher_logits.detach().float() / float(max(temperature, 1e-3))
    probs = F.softmax(scaled, dim=-1)
    entropy = -(probs * probs.clamp_min(1e-8).log()).sum(dim=-1)
    norm_entropy = entropy / math.log(max(int(probs.size(-1)), 2))
    top2 = probs.topk(min(2, probs.size(-1)), dim=-1).values
    margin = top2[:, 0] - (top2[:, 1] if top2.size(1) > 1 else 0.0)
    entropy_gate = torch.sigmoid((float(entropy_center) - norm_entropy) / float(max(entropy_width, 1e-4)))
    margin_gate = torch.sigmoid((margin - float(margin_center)) / float(max(margin_width, 1e-4)))
    gate = entropy_gate * margin_gate
    floor = float(max(0.0, min(min_gate, 1.0)))
    return (floor + (1.0 - floor) * gate).view(-1, 1)


def apply_score_residual_to_logits(
    feature_logits: torch.Tensor,
    score_logits: Optional[Mapping[str, torch.Tensor]],
    score_prior: Optional[torch.Tensor],
    modality_mask: torch.Tensor,
    args: argparse.Namespace,
    *,
    enabled: Optional[bool] = None,
    weight_factor: float = 1.0,
) -> torch.Tensor:
    """Add optional V26 score-evidence residual to final species retrieval logits.

    The fused visual feature remains the main student.  The residual is a
    deliberately narrow calibration path from frozen single-modal SemCLIP
    evidence, used only when enabled by config/CLI.
    """
    use_residual = bool(getattr(args, "score_residual_enabled", False)) if enabled is None else bool(enabled)
    weight = float(getattr(args, "score_residual_weight", 0.0)) * float(weight_factor)
    if not use_residual or weight <= 0.0 or score_logits is None:
        return feature_logits
    teacher_logits = _weighted_teacher_logits(
        score_logits,
        score_prior,
        modality_mask,
        teacher_mode=getattr(args, "score_teacher_mode", "prior"),
        fixed_weights=getattr(args, "score_teacher_fixed_weights", "1.0,0.45,0.05"),
        prior_mix=float(getattr(args, "score_teacher_prior_mix", 0.0)),
    )
    residual = _score_residual_values(
        teacher_logits,
        mode=getattr(args, "score_residual_mode", "logprob"),
        temperature=float(getattr(args, "score_residual_temperature", 0.75)),
    )
    if bool(getattr(args, "score_residual_confidence_gate", False)):
        residual = residual * _score_residual_confidence_gate(
            teacher_logits,
            temperature=float(getattr(args, "score_residual_temperature", 0.75)),
            entropy_center=float(getattr(args, "score_residual_entropy_center", 0.72)),
            entropy_width=float(getattr(args, "score_residual_entropy_width", 0.12)),
            margin_center=float(getattr(args, "score_residual_margin_center", 0.035)),
            margin_width=float(getattr(args, "score_residual_margin_width", 0.020)),
            min_gate=float(getattr(args, "score_residual_min_gate", 0.25)),
        ).to(device=feature_logits.device, dtype=feature_logits.dtype)
    return feature_logits.float() + weight * residual.to(device=feature_logits.device, dtype=feature_logits.dtype)


def score_residual_ce_loss(
    feature_logits: torch.Tensor,
    labels: torch.Tensor,
    score_logits: Optional[Mapping[str, torch.Tensor]],
    score_prior: Optional[torch.Tensor],
    modality_mask: torch.Tensor,
    args: argparse.Namespace,
    *,
    enabled: bool = True,
    weight_factor: float = 1.0,
) -> torch.Tensor:
    """Train-time retrieval CE on score-calibrated logits for V26B."""
    if (
        not enabled
        or not bool(getattr(args, "score_residual_enabled", False))
        or float(getattr(args, "score_residual_ce_weight", 0.0)) <= 0.0
        or score_logits is None
    ):
        return feature_logits.new_tensor(0.0)
    calibrated = apply_score_residual_to_logits(
        feature_logits,
        score_logits,
        score_prior,
        modality_mask,
        args,
        enabled=True,
        weight_factor=weight_factor,
    )
    return F.cross_entropy(calibrated.float(), labels)


def build_score_logit_lookups(
    args: argparse.Namespace,
    species_profiles: Mapping[str, object],
    device: torch.device,
    expected_mappings: Optional[Mapping[str, Mapping[str, int]]] = None,
) -> Dict[str, ScoreLogitLookup]:
    """Collect/load formal single-modal SemCLIP logits for V26B guidance."""
    score_args = argparse.Namespace(
        train_csv=args.train_csv,
        val_csv=args.val_csv,
        test_csv=args.test_csv,
        species_profile_path=args.species_profile,
        semclip_ckpt_optical=args.semclip_ckpt_optical,
        semclip_ckpt_msi=args.semclip_ckpt_msi,
        semclip_ckpt_sar=args.semclip_ckpt_sar,
        image_root=args.score_image_root,
        label_root=args.score_label_root,
        input_size=args.score_input_size,
        logit_cache_root=args.score_logit_cache_root,
        use_logit_cache=bool(args.use_score_logit_cache),
        max_train_samples=args.max_train_samples or 0,
        max_val_samples=args.max_val_samples or 0,
        max_test_samples=args.max_test_samples or 0,
        batch_size=args.batch_size,
        logit_batch_size=args.score_logit_batch_size,
        num_workers=args.num_workers,
        prototype_batch_size=args.score_prototype_batch_size,
    )
    score_args.native_logit_batch_sizes = native_logit_batch_sizes(score_args)

    optical_ckpt = torch.load(args.semclip_ckpt_optical, map_location="cpu")
    optical_cfg = optical_ckpt.get("config", {}) if isinstance(optical_ckpt, Mapping) else {}
    if isinstance(optical_cfg, Mapping):
        if optical_cfg.get("species_profile_path"):
            score_args.species_profile_path = optical_cfg["species_profile_path"]
        if optical_cfg.get("image_root") and not args.score_image_root:
            score_args.image_root = optical_cfg["image_root"]
        if optical_cfg.get("label_root") and not args.score_label_root:
            score_args.label_root = optical_cfg["label_root"]

    train_ds_for_aux = semclip_dataset(
        "optical",
        args.train_csv,
        args.score_input_size,
        species_profiles,
        image_root=score_args.image_root,
        label_root=score_args.label_root,
    )
    text_queries = optical_ckpt.get("text_queries") if isinstance(optical_ckpt, Mapping) else None
    if not text_queries:
        text_queries = build_semclip_text_queries(train_ds_for_aux)
    mappings = optical_ckpt.get("mappings") if isinstance(optical_ckpt, Mapping) else None
    if not mappings:
        mappings = build_semclip_label_mappings(text_queries)
    class_reorder: Optional[torch.Tensor] = None
    if expected_mappings is not None:
        for level in ("species",):
            expected_names = [None] * len(expected_mappings[level])
            teacher_names = [None] * len(mappings[level])
            for name, idx in expected_mappings[level].items():
                expected_names[int(idx)] = str(name)
            for name, idx in mappings[level].items():
                teacher_names[int(idx)] = str(name)
            if expected_names != teacher_names:
                if set(expected_names) != set(teacher_names):
                    raise ValueError(
                        "V26 score guidance class set mismatch for "
                        f"{level}: fusion mappings and SemCLIP teacher mappings differ."
                    )
                if level == "species":
                    teacher_index = {name: idx for idx, name in enumerate(teacher_names)}
                    class_reorder = torch.tensor(
                        [teacher_index[name] for name in expected_names],
                        dtype=torch.long,
                    )
                    print(
                        "  [ScoreGuidance] SemCLIP teacher species order differs; "
                        "reordering teacher logits to match fusion mappings."
                    )
    _ = build_semclip_species_hierarchy_maps(text_queries, mappings)

    lookups: Dict[str, ScoreLogitLookup] = {}
    for split_name, csv_path in (
        ("train", args.train_csv),
        ("val", args.val_csv),
        ("test", args.test_csv),
    ):
        data = collect_or_load_split_logits(
            split_name,
            csv_path,
            train_ds_for_aux,
            text_queries,
            mappings,
            species_profiles,
            score_args,
            device,
        )
        lookups[split_name] = ScoreLogitLookup(data, class_reorder=class_reorder)
    return lookups


# ═══════════════════════════════════════════════════════════════
# 1. Build encoders.
# ═══════════════════════════════════════════════════════════════

def build_pretrained_visual_encoders(
    device: torch.device,
    num_classes: Optional[Mapping[str, int]] = None,
) -> Dict[str, nn.Module]:
    """Build Optical, MSI, and SAR encoders from their pretrained backbones."""
    nc = num_classes or {"level0": 4, "family": 23, "genus": 37, "species": 50}

    from forest_clip.model.optical.forestclip_optical_final import (
        ForestCLIPOpticalFinalConfig,
    )
    from forest_clip.model.semclip.forestclip_msi_semclip_final import (
        ForestCLIPMSISemCLIPImageConfig,
    )
    from forest_clip.model.semclip.forestclip_sar_semclip_final import (
        ForestCLIPSARSemCLIPImageConfig,
    )
    from forest_clip.model.optical.optical_dinov3_nir_encoder import ForestOpticalDINOv3NIR
    from forest_clip.model.msi.forestclip_msi_final import ForestCLIPMSIFinal
    from forest_clip.model.sar.forestclip_sar_final import ForestCLIPSARFinal

    # Optical SemCLIP final used legacy_gate for checkpoint compatibility.
    # V25/V26 do not load that image checkpoint, so use the stronger NIRv2
    # spectral-residual optical architecture from pretrained DINOv3 instead.
    opt_kwargs = ForestCLIPOpticalFinalConfig(
        num_level0=nc["level0"],
        num_family=nc["family"],
        num_genus=nc["genus"],
        num_species=nc["species"],
    ).to_kwargs()
    opt_kwargs["return_multilevel_tokens"] = True
    msi_cfg = ForestCLIPMSISemCLIPImageConfig(
        num_level0=nc["level0"],
        num_family=nc["family"],
        num_genus=nc["genus"],
        num_species=nc["species"],
    )
    msi_kwargs = msi_cfg.to_kwargs()
    msi_kwargs["return_multilevel_tokens"] = True
    sar_cfg = ForestCLIPSARSemCLIPImageConfig(
        num_level0=nc["level0"],
        num_family=nc["family"],
        num_genus=nc["genus"],
        num_species=nc["species"],
    )
    sar_kwargs = sar_cfg.to_kwargs()
    sar_kwargs["return_multilevel_tokens"] = True

    encoders = {
        "optical": ForestOpticalDINOv3NIR(**opt_kwargs),
        "msi": ForestCLIPMSIFinal(**msi_kwargs),
        "sar": ForestCLIPSARFinal(**sar_kwargs),
    }
    for mod, enc in encoders.items():
        enc.to(device)
        total = sum(p.numel() for p in enc.parameters())
        print(f"  [PretrainedVisual] {mod}: built from pretrained backbone ({total:,} params)")
    return encoders

def build_purecls_encoders(
    device: torch.device,
    num_classes: Optional[Mapping[str, int]] = None,
    purecls_ckpt_paths: Optional[Mapping[str, str]] = None,
    target_label_mappings: Optional[Mapping[str, Mapping[str, int]]] = None,
) -> Dict[str, nn.Module]:
    """Build and freeze the three modality encoders from Stage 1 classification checkpoints."""
    nc = num_classes or {"level0": 4, "family": 23, "genus": 37, "species": 50}
    ckpt_paths = dict(purecls_ckpt_paths or PURECLS_CKPT)

    # Optical/SAR legacy checkpoints did not persist class metadata.  The
    # reproducible MSI checkpoint records the shared Stage-1 text-query order
    # used by all three official classifier heads.
    mapping_ckpt = torch.load(ckpt_paths["msi"], map_location="cpu", weights_only=False)
    source_mappings = mapping_ckpt.get("label_mappings", {}) if isinstance(mapping_ckpt, Mapping) else {}
    if target_label_mappings is not None:
        permutations: Dict[str, torch.Tensor] = {}
        expanding_label_space = False
        for level in MODEL_LEVELS:
            source = source_mappings.get(level)
            target = target_label_mappings.get(level)
            if not isinstance(source, Mapping) or not isinstance(target, Mapping):
                raise RuntimeError(f"Missing class mapping for PureCLS level={level}")
            missing = sorted(set(target) - set(source))
            if missing:
                expanding_label_space = True
                print(
                    f"  [PureCLS transfer] target {level} adds {len(missing)} labels; "
                    "classifier rows will be rebuilt while compatible visual weights are reused."
                )
                continue
            target_order = sorted(target, key=target.get)
            permutations[level] = torch.tensor([int(source[name]) for name in target_order], dtype=torch.long)
        if expanding_label_space:
            # Reindexing is only meaningful when every target class exists in the
            # source task. Expanded tasks load visual tensors by name and shape.
            permutations = {}
    else:
        permutations = {}

    from forest_clip.model.optical.forestclip_optical_final import (
        ForestCLIPOpticalFinalConfig,
        build_forestclip_optical_final,
    )
    from forest_clip.model.msi.forestclip_msi_final import (
        ForestCLIPMSIFinalConfig,
        build_forestclip_msi_final,
    )
    from forest_clip.model.sar.forestclip_sar_final import (
        ForestCLIPSARFinalConfig,
        build_forestclip_sar_final,
    )

    # Optical: DINOv3 SAT + spectral_residual NIR
    opt_config = ForestCLIPOpticalFinalConfig(
        num_level0=nc["level0"], num_family=nc["family"],
        num_genus=nc["genus"], num_species=nc["species"],
    )
    optical_kwargs = opt_config.to_kwargs()
    optical_kwargs["return_multilevel_tokens"] = True
    optical_encoder = build_forestclip_optical_final(**optical_kwargs)

    # MSI: PixelSpectral + DeCUR
    msi_config = ForestCLIPMSIFinalConfig(
        num_level0=nc["level0"], num_family=nc["family"],
        num_genus=nc["genus"], num_species=nc["species"],
    )
    msi_kwargs = msi_config.to_kwargs()
    msi_kwargs["return_multilevel_tokens"] = True
    msi_encoder = build_forestclip_msi_final(**msi_kwargs)

    # SAR: EfficientNet-B0
    sar_config = ForestCLIPSARFinalConfig(
        num_level0=nc["level0"], num_family=nc["family"],
        num_genus=nc["genus"], num_species=nc["species"],
    )
    sar_kwargs = sar_config.to_kwargs()
    sar_kwargs["return_multilevel_tokens"] = True
    sar_encoder = build_forestclip_sar_final(**sar_kwargs)

    encoders = {"optical": optical_encoder, "msi": msi_encoder, "sar": sar_encoder}
    for mod, enc in encoders.items():
        enc.to(device)
        enc._forestclip_logit_reindex = permutations

    # Load classification checkpoints.
    for mod, ckpt_path in ckpt_paths.items():
        if mod not in encoders:
            continue
        if not ckpt_path or not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"PureCLS checkpoint not found for {mod}: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu")
        state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        if not isinstance(state, dict):
            raise ValueError(f"Unexpected checkpoint format for {mod}: {ckpt_path}")
        target_state = encoders[mod].state_dict()
        compatible = {
            key: value for key, value in state.items()
            if key in target_state
            and isinstance(value, torch.Tensor)
            and tuple(value.shape) == tuple(target_state[key].shape)
        }
        msg = encoders[mod].load_state_dict(compatible, strict=False)
        loaded = len(compatible)
        if loaded <= 0:
            raise RuntimeError(f"No parameters loaded for {mod} from {ckpt_path}")
        skipped = len(state) - loaded
        print(f"  [PureCLS] {mod}: loaded {loaded} tensors"
              f" (shape/name skipped={skipped}, missing={len(msg.missing_keys)})")

    # Freeze all encoder parameters.
    for mod, enc in encoders.items():
        for p in enc.parameters():
            p.requires_grad_(False)
        total = sum(p.numel() for p in enc.parameters())
        print(f"  {mod} encoder: frozen ({total:,} params)")

    return encoders


def _ensure_encoder_geo_module(encoder: nn.Module, modality: str) -> bool:
    """Attach encoder-level geo MLP if an official SemCLIP encoder lacks one."""
    if getattr(encoder, "geo_mlp", None) is not None:
        setattr(encoder, "use_encoder_geo", True)
        return False
    dropout_obj = getattr(encoder, "dropout", 0.05)
    dropout = float(dropout_obj.p) if isinstance(dropout_obj, nn.Dropout) else float(dropout_obj)
    if modality == "optical":
        out_dim = int(getattr(encoder, "feature_dim", getattr(encoder, "global_dim", 768)))
        encoder.geo_mlp = EncoderGeoMLP(out_dim=out_dim, hidden_dim=256, dropout=dropout, output_mode="bias")
    elif modality == "msi":
        out_dim = int(getattr(encoder, "pixel_embed_dim", 256))
        encoder.geo_mlp = EncoderGeoMLP(out_dim=out_dim, hidden_dim=256, dropout=dropout, output_mode="bias")
    elif modality == "sar":
        if getattr(encoder, "features", None) is None:
            setattr(encoder, "use_encoder_geo", False)
            return False
        encoder.geo_mlp = EncoderGeoMLP(out_dim=80, hidden_dim=128, dropout=dropout, output_mode="film")
    else:
        raise ValueError(f"Unsupported modality for encoder geo: {modality}")
    head = getattr(encoder.geo_mlp, "head", None)
    if isinstance(head, nn.Linear):
        nn.init.normal_(head.weight, std=1e-4)
        nn.init.zeros_(head.bias)
    scale = getattr(encoder.geo_mlp, "scale", None)
    if isinstance(scale, nn.Parameter):
        with torch.no_grad():
            scale.fill_(0.03)
    setattr(encoder, "use_encoder_geo", True)
    return True


def build_semclip_image_encoders(
    device: torch.device,
    num_classes: Mapping[str, int],
    ckpt_paths: Mapping[str, str],
    *,
    force_encoder_geo: bool = False,
) -> Dict[str, nn.Module]:
    """Build official single-modal SemCLIP image encoders from checkpoints."""
    encoders: Dict[str, nn.Module] = {}
    for mod in MODALITIES:
        ckpt_path = str(ckpt_paths.get(mod, ""))
        if not ckpt_path or not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"SemCLIP image checkpoint not found for {mod}: {ckpt_path}")
        encoder, semclip_args = build_image_encoder_from_checkpoint(
            mod,
            ckpt_path,
            num_classes,
            device,
            force_encoder_geo=force_encoder_geo,
        )
        if hasattr(encoder, "return_multilevel_tokens"):
            setattr(encoder, "return_multilevel_tokens", True)
        geo_added = False
        if force_encoder_geo:
            geo_added = _ensure_encoder_geo_module(encoder, mod)
        for param in encoder.parameters():
            param.requires_grad_(False)
        total = sum(p.numel() for p in encoder.parameters())
        print(
            f"  [SemCLIPImage] {mod}: loaded official image_encoder "
            f"from {ckpt_path} ({total:,} params, modality={getattr(semclip_args, 'modality', mod)}, "
            f"encoder_geo={bool(getattr(semclip_args, 'use_encoder_geo', False)) or force_encoder_geo}, "
            f"geo_added={geo_added})"
        )
        encoders[mod] = encoder
    return encoders


def configure_fusion_encoder_trainability(
    encoders: Mapping[str, nn.Module],
    mode: str = "frozen",
) -> Dict[str, Dict[str, int]]:
    """Configure encoder fine-tuning scopes for the fusion model."""
    if mode not in {"frozen", "light", "same_as_single", "full"}:
        raise ValueError(f"Unsupported encoder_train_mode={mode}")
    report: Dict[str, Dict[str, int]] = {}
    light_needles = {
        "optical": (
            "lora", "nir", "spectral", "alpha", "global_proj", "token_proj",
            "feature_projector", "center_pool", "geo_mlp",
        ),
        "msi": (
            "lora", "decur_branch.layer3", "decur_branch.layer4", "decur_branch.proj",
            "pixel_encoder", "perceiver", "spectral", "band", "index", "trait",
            "global_proj", "token_proj", "feature_projector", "geo_mlp",
        ),
        "sar": (
            "lora", "features.5", "features.6", "features.7", "features.8",
            "blocks.5", "blocks.6", "effnet_feature_proj", "effnet_token_proj", "effnet_mid_token_proj",
            "decur_encoder.layer3", "decur_encoder.layer4", "speckle", "structure",
            "global_proj", "token_proj", "feature_projector", "geo_mlp",
        ),
    }
    single_needles = {
        "optical": (
            # DINOv3 LoRA + NIR/spectral residual branch, matching optical
            # single-modal SemCLIP/CLS trainability without full ViT tuning.
            "lora", "nir", "spectral", "alpha", "adapter", "global_proj",
            "token_proj", "feature_projector", "center_pool", "geo_mlp",
        ),
        "msi": (
            # MSI is dual-branch. Keep both spectral-main and DeCUR auxiliary
            # adaptive, close to MSI single-modal training.
            "lora", "decur", "layer3", "layer4", "pixel_encoder", "perceiver",
            "spectral", "band", "index", "trait", "global_proj", "token_proj",
            "feature_projector", "fusion", "alpha", "geo_mlp",
        ),
        "sar": (
            # SAR encoder is small; single-modal training is close to full.
            "features", "blocks", "effnet", "speckle", "structure", "global_proj",
            "token_proj", "feature_projector", "classifier", "head", "geo_mlp",
        ),
    }
    for mod, enc in encoders.items():
        total = trainable = 0
        for name, param in enc.named_parameters():
            total += param.numel()
            if mode == "full":
                train = True
            elif mode == "light":
                lowered = name.lower()
                train = any(needle in lowered for needle in light_needles.get(mod, ()))
            elif mode == "same_as_single":
                lowered = name.lower()
                train = any(needle in lowered for needle in single_needles.get(mod, ()))
            else:
                train = False
            param.requires_grad_(train)
            if train:
                trainable += param.numel()
        report[mod] = {"total": total, "trainable": trainable}
    return report


def sync_fusion_dataset_label_root(label_root: str) -> None:
    """Use the dataset label root consistently with the sample table and image paths."""
    fusion_data.DEFAULT_LABEL_ROOT = label_root
    globals()["DEFAULT_LABEL_ROOT"] = label_root


def extract_encoder_features(
    encoders: Dict[str, nn.Module],
    batch: Mapping[str, torch.Tensor],
    device: torch.device,
    *,
    use_geo: bool = False,
    detach_features: bool = True,
) -> Dict[str, Dict[str, torch.Tensor]]:
    """Extract global and token features for each available modality."""
    feats: Dict[str, Dict[str, torch.Tensor]] = {}
    rows = batch.get("csv_rows") or batch.get("text_data") or []
    geo = batch.get("geo", batch.get("aux_data")) if use_geo else None
    geo_mask = batch.get("geo_mask", batch.get("aux_mask")) if use_geo else None
    if isinstance(geo, torch.Tensor):
        geo = geo.to(device)
    if isinstance(geo_mask, torch.Tensor):
        geo_mask = geo_mask.to(device)

    context = torch.no_grad() if detach_features else torch.enable_grad()
    with context:
        for mod in MODALITIES:
            image_key = f"{mod}_images"
            if image_key in batch:
                images = batch[image_key].to(device)
            else:
                images = batch[mod].to(device)

            if mod == "msi":
                out = encoders[mod](
                    images, move_row_keys(rows), None, None, None,
                    geo=geo, geo_mask=geo_mask,
                )
            else:
                out = encoders[mod](images, geo=geo, geo_mask=geo_mask)

            feats[mod] = {
                "global_feature": out["global_feature"].detach().float() if detach_features else out["global_feature"].float(),
                "tokens": out.get("tokens"),
            }
            for extra_key in ("early_tokens", "early_tokens_native", "mid_tokens", "mid_tokens_native"):
                value = out.get(extra_key)
                if isinstance(value, torch.Tensor):
                    feats[mod][extra_key] = value.detach().float() if detach_features else value.float()
            if isinstance(out.get("logits"), Mapping):
                feats[mod]["logits"] = {
                    level: tensor.detach().float() if detach_features else tensor.float()
                    for level, tensor in out["logits"].items()
                    if isinstance(tensor, torch.Tensor)
                }
            if mod == "msi" and "spectral_feature" in out:
                value = out["spectral_feature"]
                feats[mod]["spectral_feature"] = value.detach().float() if detach_features else value.float()
            if mod == "msi" and "decur_feature" in out:
                value = out["decur_feature"]
                feats[mod]["decur_feature"] = value.detach().float() if detach_features else value.float()
            if feats[mod]["tokens"] is not None:
                tokens = feats[mod]["tokens"]
                feats[mod]["tokens"] = tokens.detach().float() if detach_features else tokens.float()
    return feats


# ═══════════════════════════════════════════════════════════════
# 2. Build text and context prototypes.
# ═══════════════════════════════════════════════════════════════

def build_text_queries_from_rows(
    train_rows: List[Mapping[str, object]],
    species_profiles: Optional[Mapping[str, object]] = None,
) -> List[Dict[str, str]]:
    """Build deduplicated class text queries using the single-modal SemCLIP schema."""
    seen = set()
    queries: List[Dict[str, str]] = []
    for row in train_rows:
        item = {
            key: str(row.get(key, "")).strip()
            for key in CSV_LEVELS
        }
        item = enrich_text_item(item, species_profiles or {})
        key = tuple(item[k] for k in CSV_LEVELS)
        if key in seen:
            continue
        seen.add(key)
        queries.append(item)
    return queries


def enrich_rows(
    rows: List[Mapping[str, object]],
    species_profiles: Optional[Mapping[str, object]] = None,
) -> List[Dict[str, object]]:
    """Apply the same species-profile text enrichment used by SemCLIP prototypes."""
    enriched: List[Dict[str, object]] = []
    for row in rows:
        item = dict(row)
        text_item = {key: str(item.get(key, "")).strip() for key in CSV_LEVELS}
        text_item = enrich_text_item(text_item, species_profiles or {})
        item.update(text_item)
        enriched.append(item)
    return enriched


def _safe_float(value: object) -> Optional[float]:
    if value in (None, "", "None"):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def rows_from_batch(batch: Mapping[str, object]) -> List[Dict[str, str]]:
    rows = batch.get("csv_rows") or batch.get("text_data") or []
    return [dict(r) for r in rows]


def labels_from_rows(
    rows: List[Mapping[str, object]],
    mappings: Mapping[str, Mapping[str, int]],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    labels = {level: torch.zeros(len(rows), dtype=torch.long, device=device) for level in MODEL_LEVELS}
    for idx, row in enumerate(rows):
        for level, csv_key in MODEL_TO_CSV.items():
            labels[level][idx] = int(mappings[level].get(str(row.get(csv_key, "")).strip(), 0))
    return labels


def apply_subset_mask(base_mask: torch.Tensor, subset: str) -> torch.Tensor:
    if subset not in SUBSETS:
        raise ValueError(f"Unsupported subset={subset}")
    subset_mask = torch.tensor(SUBSETS[subset], dtype=base_mask.dtype, device=base_mask.device).view(1, 3)
    return base_mask.to(dtype=base_mask.dtype) * subset_mask


def update_species_derived_metrics(
    bucket: Dict[str, Dict[str, int]],
    species_scores: torch.Tensor,
    labels: Mapping[str, torch.Tensor],
    hierarchy_maps: Mapping[str, torch.Tensor],
) -> None:
    """Update formal hierarchy metrics derived from species retrieval."""
    top1_species = species_scores.argmax(dim=-1)
    top5_species = species_scores.topk(min(5, species_scores.size(1)), dim=-1).indices
    species_ranks = (
        species_scores.argsort(dim=-1, descending=True)
        .eq(labels["species"].unsqueeze(1))
        .float()
        .argmax(dim=1)
        + 1
    )
    maps = {
        "species": None,
        "genus": hierarchy_maps["species_to_genus"].to(species_scores.device),
        "family": hierarchy_maps["species_to_family"].to(species_scores.device),
        "level0": hierarchy_maps["species_to_level0"].to(species_scores.device),
    }
    for b in range(species_scores.size(0)):
        true_species = int(labels["species"][b].item())
        if true_species < 0 or true_species >= species_scores.size(1):
            continue
        for level in MODEL_LEVELS:
            bucket[level]["total"] += 1
            if level == "species":
                pred_top1 = int(top1_species[b].item())
                pred_top5 = top5_species[b]
                target = true_species
            else:
                mapping = maps[level]
                target = int(labels[level][b].item())
                pred_top1 = int(mapping[top1_species[b]].item())
                pred_top5 = mapping[top5_species[b]]
            if pred_top1 == target:
                bucket[level]["top1"] += 1
            if bool((pred_top5 == target).any().item()):
                bucket[level]["top5"] += 1
        species_bucket = bucket["species"]
        species_bucket["reciprocal_rank_sum"] = species_bucket.get("reciprocal_rank_sum", 0.0) + (
            1.0 / float(species_ranks[b].item())
        )


def finalize_metrics(bucket: Dict[str, Dict[str, int]]) -> Dict[str, Dict[str, float]]:
    metrics: Dict[str, Dict[str, float]] = {}
    for level in MODEL_LEVELS:
        total = max(bucket[level]["total"], 1)
        metrics[level] = {
            "top1": round(bucket[level]["top1"] / total * 100.0, 2),
            "top5": round(bucket[level]["top5"] / total * 100.0, 2),
            "total": bucket[level]["total"],
        }
        if level == "species":
            metrics[level]["mrr"] = round(
                float(bucket[level].get("reciprocal_rank_sum", 0.0)) / total,
                4,
            )
    return metrics


def update_species_topk_bucket(
    bucket: Dict[str, int],
    scores: torch.Tensor,
    labels: torch.Tensor,
) -> None:
    """Update a compact species Top-1/Top-5 bucket for diagnostics only."""
    if scores.numel() == 0:
        return
    labels = labels.to(device=scores.device).long().view(-1)
    valid = (labels >= 0) & (labels < scores.size(1))
    if not valid.any():
        return
    valid_scores = scores[valid]
    valid_labels = labels[valid]
    top1 = valid_scores.argmax(dim=-1)
    top5 = valid_scores.topk(min(5, valid_scores.size(1)), dim=-1).indices
    bucket["top1"] += int((top1 == valid_labels).sum().item())
    bucket["top5"] += int((top5 == valid_labels.view(-1, 1)).any(dim=-1).sum().item())
    bucket["total"] += int(valid_labels.numel())


def finalize_topk_bucket(bucket: Mapping[str, int]) -> Dict[str, float]:
    total = max(int(bucket.get("total", 0)), 1)
    return {
        "top1": round(float(bucket.get("top1", 0)) / total * 100.0, 2),
        "top5": round(float(bucket.get("top5", 0)) / total * 100.0, 2),
        "total": int(bucket.get("total", 0)),
    }


def load_yaml_config(path: Optional[str]) -> Dict[str, object]:
    if not path:
        return {}
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    data = yaml.safe_load(cfg_path.read_text()) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return data


def apply_config_defaults(args: argparse.Namespace, cfg: Mapping[str, object], parser: argparse.ArgumentParser) -> argparse.Namespace:
    """Apply YAML defaults, keeping explicit CLI overrides."""
    cli_keys = set()
    for token in sys.argv[1:]:
        if not token.startswith("--"):
            continue
        key = token.lstrip("-").replace("-", "_")
        cli_keys.add(key)
        if key.startswith("no_"):
            cli_keys.add(key[3:])
    defaults = {action.dest: action.default for action in parser._actions if action.dest != "help"}
    flat: Dict[str, object] = {}
    for section in ("paths", "training", "model", "loss", "ablation"):
        value = cfg.get(section)
        if isinstance(value, Mapping):
            flat.update(value)
    if "resume" in cfg:
        flat["resume"] = cfg["resume"]
    for key, value in flat.items():
        if value is None:
            continue
        if key in {"use_image_geo", "use_geo_tokens", "use_final_geo_fusion", "image_geo_fusion_mode"}:
            continue
        if key not in defaults or key in cli_keys:
            continue
        if getattr(args, key, defaults[key]) == defaults[key]:
            setattr(args, key, value)
    if isinstance(cfg.get("model"), Mapping):
        model_cfg = cfg["model"]
        if "use_image_geo" in model_cfg and "disable_geo" not in cli_keys:
            args.disable_geo = not bool(model_cfg["use_image_geo"])
        if "use_geo_tokens" in model_cfg and "use_geo_tokens" not in cli_keys:
            args.use_geo_tokens = bool(model_cfg["use_geo_tokens"])
        if "use_final_geo_fusion" in model_cfg and "use_final_geo_fusion" not in cli_keys:
            args.use_final_geo_fusion = bool(model_cfg["use_final_geo_fusion"])
        if "image_geo_fusion_mode" in model_cfg and "image_geo_fusion_mode" not in cli_keys:
            args.image_geo_fusion_mode = str(model_cfg["image_geo_fusion_mode"])
    return args


def write_summary(
    path: Path,
    args: argparse.Namespace,
    best_val: float,
    test_metrics: Mapping[str, Mapping[str, Mapping[str, float]]],
    breakdown: Mapping[str, Mapping[str, float]],
    ckpt_dir: Path,
) -> None:
    display_name = fusion_display_name(args)
    score_guided = fusion_version_tag(args) in {"v26", "v27"}
    if score_guided:
        distill_desc = (
            f"teacher={getattr(args, 'score_teacher_mode', 'prior')}, "
            f"weights={getattr(args, 'score_teacher_fixed_weights', '1.0,0.45,0.05')}, "
            f"kl_w={float(getattr(args, 'score_distill_weight', 0.0)):.3f}"
        )
        rerank_desc = (
            f"candidate_rerank_w={float(getattr(args, 'score_candidate_rerank_weight', 0.0)):.3f}, "
            f"teacher_topk={int(getattr(args, 'score_candidate_teacher_topk', 5))}, "
            f"student_topk={int(getattr(args, 'score_candidate_student_topk', 5))}, "
            f"group_query_aux_w={float(getattr(args, 'group_query_aux_weight', 0.0)):.3f}"
        )
        if bool(getattr(args, "score_residual_enabled", False)):
            score_guidance_desc = (
                f"gate prior + score distillation ({distill_desc}) + GT candidate rerank "
                f"({rerank_desc}) + optional final-logit residual "
                f"(w={float(getattr(args, 'score_residual_weight', 0.0)):.3f}, "
                f"T={float(getattr(args, 'score_residual_temperature', 0.75)):.3f}, "
                f"mode={getattr(args, 'score_residual_mode', 'logprob')})"
            )
        else:
            score_guidance_desc = (
                f"gate prior + score distillation ({distill_desc}) + GT candidate rerank "
                f"({rerank_desc}); inference residual disabled"
            )
    else:
        score_guidance_desc = "disabled"
    lines = [
        f"# {display_name}",
        "",
        "- route: balanced multi-level native visual token fusion -> GGT image-side geo + frozen text/context CLIP retrieval",
        f"- fusion_version: `{fusion_version_tag(args)}`",
        f"- score_guidance: `{score_guidance_desc}`",
        f"- run_name: `{args.run_name}`",
        f"- best_val_score: `{best_val:.2f}`",
        f"- best_score_policy: `species_top1 + {args.best_top5_weight} * species_top5 + {args.best_missing_weight} * missing_mean`",
        f"- encoder_source_policy: `{ENCODER_SOURCE_POLICY}`",
        f"- context_init_source: `{args.context_init_source}`",
        f"- stageb_calibration: `logit_scale_init={args.logit_scale_init}, temperature={args.logit_scale_value}, geo_warmup={args.geo_warmup_start_epoch}+{args.geo_warmup_epochs}, missing_warmup={args.missing_warmup_start_epoch}+{args.missing_warmup_epochs}, best_start_epoch={args.best_start_epoch}`",
        f"- ce_probe_checkpoint_policy: `formal final training does not load CE-probe checkpoints unless allow_visual_warmup_init=true`",
        f"- checkpoint: `{ckpt_dir / 'best_model.pth'}`",
        f"- formal_metric_policy: `species retrieval first; genus/family/level0 are derived via species taxonomy maps`",
        "",
        "## Test Metrics",
        "",
    ]
    for subset, metrics in test_metrics.items():
        lines.extend([
            f"### {subset}",
            "",
            "| Level | Top-1 | Top-5 | Total |",
            "|---|---:|---:|---:|",
        ])
        for level in MODEL_LEVELS:
            m = metrics[level]
            lines.append(f"| {level} | {m['top1']:.2f} | {m['top5']:.2f} | {int(m['total'])} |")
        lines.append("")
    lines.extend([
        "## Parameter Breakdown",
        "",
        "| Module | Total | Trainable | Trainable Ratio |",
        "|---|---:|---:|---:|",
    ])
    for name, stats in breakdown.items():
        lines.append(
            f"| {name} | {int(stats['total']):,} | {int(stats['trainable']):,} | {float(stats['trainable_ratio']):.4f}% |"
        )
    lines.extend([
        "",
        "## Config",
        "",
        "```json",
        json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, indent=2, ensure_ascii=False),
        "```",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def make_level_queries(
    text_queries: List[Dict[str, str]],
    mappings: Mapping[str, Mapping[str, int]],
) -> Dict[str, List[Dict[str, str]]]:
    """Build text queries for each taxonomy level."""
    output: Dict[str, List[Dict[str, str]]] = {}
    for level in MODEL_LEVELS:
        csv_key = MODEL_TO_CSV[level]
        queries: List[Optional[Dict[str, str]]] = [None] * len(mappings[level])
        exemplar: Dict[str, Dict[str, str]] = {}
        for item in text_queries:
            name = str(item.get(csv_key, "")).strip()
            if name in mappings[level] and name not in exemplar:
                exemplar[name] = item
        for name, idx in mappings[level].items():
            item = exemplar.get(name, {})
            if level == "level0":
                query = {"level0": name, "level1_family": "", "level2_genus": "", "level3_species": ""}
            elif level == "family":
                query = {
                    "level0": item.get("level0", ""),
                    "level1_family": name,
                    "level2_genus": "",
                    "level3_species": "",
                }
            elif level == "genus":
                query = {
                    "level0": item.get("level0", ""),
                    "level1_family": item.get("level1_family", ""),
                    "level2_genus": name,
                    "level3_species": "",
                }
            else:
                query = item
            queries[idx] = query
        output[level] = [q or {} for q in queries]
    return output


def build_class_aux_prototypes_from_rows(
    train_rows: List[Mapping[str, object]],
    text_queries: List[Dict[str, str]],
    mappings: Mapping[str, Mapping[str, int]],
    label_root: str = DEFAULT_LABEL_ROOT,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build class-level means of the 27 geographic variables for species prototypes."""
    sums = torch.zeros(len(mappings["species"]), len(DEFAULT_AUX_FIELDS), dtype=torch.float32)
    masks = torch.zeros_like(sums, dtype=torch.float32)
    counts = torch.zeros(len(mappings["species"]), 1, dtype=torch.float32)

    for row in train_rows:
        sid = str(row.get("sample_id", "")).strip()
        species = str(row.get("level3_species", "")).strip()
        if not sid or species not in mappings["species"]:
            continue
        aux_path = os.path.join(label_root, f"{sid}.auxiliary.json")
        if not os.path.exists(aux_path):
            continue
        aux_json = _read_json(aux_path).copy()
        sp_idx = mappings["species"][species]
        aux_values = []
        aux_mask_values = []
        for field in DEFAULT_AUX_FIELDS:
            value_f = _safe_float(aux_json.get(field))
            if value_f is None and field in {"longitude", "latitude"}:
                value_f = _safe_float(row.get(field))
            if value_f is None:
                aux_values.append(0.0)
                aux_mask_values.append(False)
            else:
                aux_values.append(value_f)
                aux_mask_values.append(True)
        aux = torch.tensor(aux_values, dtype=torch.float32)
        aux_mask = torch.tensor(aux_mask_values, dtype=torch.float32)
        sums[sp_idx] += aux * aux_mask
        masks[sp_idx] += aux_mask
        counts[sp_idx] += 1.0

    aux_proto = sums / masks.clamp_min(1.0)
    aux_mask_proto = masks > 0
    for query in text_queries:
        species = str(query.get("level3_species", "")).strip()
        sp_idx = mappings["species"].get(species)
        if sp_idx is not None and counts[sp_idx].item() == 0:
            aux_mask_proto[sp_idx] = False
    return aux_proto, aux_mask_proto


@torch.no_grad()
def build_context_prototypes(
    model: ForestCLIPOCMRFV25,
    train_rows: List[Mapping[str, object]],
    mappings: Mapping[str, Mapping[str, int]],
    device: torch.device,
    species_profiles: Optional[Mapping[str, object]] = None,
    label_root: str = DEFAULT_LABEL_ROOT,
    batch_size: int = 128,
) -> Dict[str, torch.Tensor]:
    """Build class-level text prototypes."""
    text_queries = build_text_queries_from_rows(train_rows, species_profiles)
    level_queries = make_level_queries(text_queries, mappings)

    context_encoder = model.context_encoder
    context_encoder.eval()
    use_context_geo = bool(getattr(context_encoder, "use_context_geo", False))
    aux_proto = aux_mask_proto = None
    if use_context_geo:
        aux_proto, aux_mask_proto = build_class_aux_prototypes_from_rows(
            train_rows, text_queries, mappings, label_root=label_root,
        )

    protos: Dict[str, torch.Tensor] = {}
    for level in MODEL_LEVELS:
        queries = level_queries[level]
        if level == "species":
            total = len(queries)
            embeds = []
            for start in range(0, total, batch_size):
                chunk = queries[start:start + batch_size]
                if use_context_geo and aux_proto is not None and aux_mask_proto is not None:
                    aux_chunk = aux_proto[start:start + batch_size].clone()
                    mask_chunk = aux_mask_proto[start:start + batch_size].clone()
                else:
                    aux_chunk = torch.zeros(len(chunk), len(DEFAULT_AUX_FIELDS), dtype=torch.float32)
                    mask_chunk = torch.zeros(len(chunk), len(DEFAULT_AUX_FIELDS), dtype=torch.bool)
                ctx = context_encoder(
                    chunk, aux_chunk.to(device), mask_chunk.to(device),
                )
                embeds.append(ctx["context_feature"].cpu())
            proto = torch.cat(embeds, dim=0)
        else:
            ctx = context_encoder(
                queries,
                torch.zeros(len(queries), len(DEFAULT_AUX_FIELDS), device=device),
                torch.zeros(len(queries), len(DEFAULT_AUX_FIELDS), device=device, dtype=torch.bool),
            )
            proto = ctx["context_feature"].cpu()
        proto = F.normalize(proto.to(torch.float32), dim=-1)
        protos[level] = proto
    return protos


# ═══════════════════════════════════════════════════════════════
# 3. Define losses.
# ═══════════════════════════════════════════════════════════════

def _compute_rank_loss(
    image_feature: torch.Tensor,
    text_prototypes: torch.Tensor,
    labels: torch.Tensor,
    hierarchy_maps,
    logit_scale: torch.Tensor,
    topk: int = 5,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Compute a taxonomy-aware ranking loss that moves the target class above related negatives."""
    B = image_feature.size(0)
    sim = F.normalize(image_feature, dim=-1) @ text_prototypes.t()
    scores = sim * logit_scale
    loss = torch.tensor(0.0, device=image_feature.device)
    for i in range(B):
        target = labels[i].item()
        positive_mask = torch.zeros(scores.size(1), device=scores.device)
        # Mark samples sharing a genus, family, or taxonomy level as positives.
        for j in range(scores.size(1)):
            if j == target:
                positive_mask[j] = 1.0
                continue
            try:
                same_genus = hierarchy_maps["species_to_genus"][target] == hierarchy_maps["species_to_genus"][j]
            except (KeyError, IndexError):
                same_genus = False
            try:
                same_family = hierarchy_maps["species_to_family"][target] == hierarchy_maps["species_to_family"][j]
            except (KeyError, IndexError):
                same_family = False
            if same_genus or same_family:
                positive_mask[j] = 0.5
        pos_scores = scores[i][positive_mask > 0]
        neg_scores = scores[i][positive_mask <= 0]
        if pos_scores.numel() > 0 and neg_scores.numel() > 0:
            per_sample = F.relu(neg_scores.max() - pos_scores.min() + 0.05).mean()
            loss = loss + per_sample
    return loss / max(B, 1)


def _same_taxonomy_mask(labels: torch.Tensor, hierarchy_maps: Mapping[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    """Build [B, C] soft-positive mask for same species/genus/family."""
    num_species = int(hierarchy_maps["species_to_genus"].numel())
    idx = torch.arange(num_species, device=device).view(1, -1)
    labels = labels.to(device).view(-1, 1)
    mask = torch.zeros(labels.size(0), num_species, device=device, dtype=torch.float32)
    valid = (labels >= 0) & (labels < num_species)
    if valid.any():
        target = labels.clamp(0, num_species - 1)
        mask.scatter_(1, target, 1.0)
        sp_to_genus = hierarchy_maps["species_to_genus"].to(device)
        sp_to_family = hierarchy_maps["species_to_family"].to(device)
        same_genus = sp_to_genus[idx] == sp_to_genus[target]
        same_family = sp_to_family[idx] == sp_to_family[target]
        mask = torch.where(same_family, torch.maximum(mask, mask.new_full(mask.shape, 0.12)), mask)
        mask = torch.where(same_genus, torch.maximum(mask, mask.new_full(mask.shape, 0.35)), mask)
        mask.scatter_(1, target, 1.0)
    return mask


def compute_hierarchy_soft_retrieval_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    hierarchy_maps: Mapping[str, torch.Tensor],
    temperature: float = 1.0,
) -> torch.Tensor:
    """Soft-label retrieval CE: species=1, same genus/family get smaller mass."""
    target = _same_taxonomy_mask(labels, hierarchy_maps, logits.device)
    target = target / target.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    return -(target * F.log_softmax(logits.float() / float(temperature), dim=-1)).sum(dim=-1).mean()


def compute_taxonomy_aware_prototype_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    hierarchy_maps: Mapping[str, torch.Tensor],
    soft_alpha: float = 0.12,
) -> torch.Tensor:
    """One compact retrieval auxiliary for final species prototypes.

    It keeps a hard species CE anchor for Top-1 while blending a small
    taxonomy-aware soft target for genus/family consistency and Top-5 coverage.
    This replaces separate prototype CE, hierarchy-soft CE, Top-K margin, and
    rank losses in the formal V25 objective.
    """
    alpha = float(max(0.0, min(soft_alpha, 0.5)))
    hard = F.cross_entropy(logits.float(), labels)
    if alpha <= 0:
        return hard
    soft = compute_hierarchy_soft_retrieval_loss(logits, labels, hierarchy_maps)
    return (1.0 - alpha) * hard + alpha * soft


def compute_topk_margin_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    topk: int = 5,
    margin: float = 0.04,
    temperature: float = 0.08,
) -> torch.Tensor:
    """Differentiable Top-K guard for final species retrieval logits.

    Pushes the true species above the current K-th score. It focuses directly
    on Top-5 candidate coverage without changing the evaluation protocol.
    """
    if logits.size(1) <= 1:
        return logits.new_tensor(0.0)
    k = min(int(topk), logits.size(1))
    true_score = logits.gather(1, labels.view(-1, 1)).squeeze(1)
    kth_score = logits.topk(k, dim=1).values[:, -1]
    return F.softplus((kth_score + float(margin) - true_score) / float(temperature)).mean() * float(temperature)


def compute_score_candidate_rerank_loss(
    student_logits: torch.Tensor,
    labels: torch.Tensor,
    teacher_logits: Optional[torch.Tensor],
    *,
    teacher_topk: int = 5,
    student_topk: int = 5,
    temperature: float = 1.0,
    mode: str = "ce",
    margin: float = 0.025,
) -> torch.Tensor:
    """GT rerank loss on teacher/student-selected hard candidates.

    WeightedLogit/SemCLIP scores are used as candidate selectors rather than
    answers to imitate.  The ground-truth class is always injected into the
    candidate set, so this loss can exceed a weak teacher instead of inheriting
    its Top-1 ceiling.
    """
    if student_logits.size(1) <= 1:
        return student_logits.new_tensor(0.0)
    num_classes = int(student_logits.size(1))
    candidate_mask = F.one_hot(labels.long(), num_classes=num_classes).bool()
    sk = max(0, min(int(student_topk), num_classes))
    if sk > 0:
        candidate_mask.scatter_(1, student_logits.detach().topk(sk, dim=1).indices, True)
    tk = max(0, min(int(teacher_topk), num_classes))
    if tk > 0 and teacher_logits is not None:
        candidate_mask.scatter_(1, teacher_logits.detach().float().topk(tk, dim=1).indices, True)

    masked_logits = student_logits.float().masked_fill(~candidate_mask, -1e4)
    mode = str(mode or "ce").lower()
    if mode == "margin":
        true_score = student_logits.float().gather(1, labels.view(-1, 1)).squeeze(1)
        negatives = student_logits.float().masked_fill(
            ~candidate_mask | F.one_hot(labels.long(), num_classes=num_classes).bool(),
            -1e4,
        )
        hard_negative = negatives.max(dim=1).values
        valid = hard_negative > -1e3
        if not valid.any():
            return student_logits.new_tensor(0.0)
        temp = float(max(temperature, 1e-3))
        return (
            F.softplus((hard_negative[valid] + float(margin) - true_score[valid]) / temp).mean()
            * temp
        )
    if mode != "ce":
        raise ValueError(f"Unsupported score_candidate_rerank_mode={mode!r}")
    return F.cross_entropy(masked_logits / float(max(temperature, 1e-3)), labels.long())


def compute_group_query_aux_loss(
    model_output: Dict[str, torch.Tensor],
    text_prototypes: torch.Tensor,
    labels: torch.Tensor,
    logit_scale: torch.Tensor,
    *,
    temperature_scale: float = 1.0,
) -> torch.Tensor:
    """Weak retrieval CE on O/M/S/cross query pools to keep grouped queries useful."""
    group_features = model_output.get("group_query_features")
    group_mask = model_output.get("group_query_mask")
    if group_features is None or group_mask is None:
        return model_output["image_feature"].new_tensor(0.0)
    B, G, D = group_features.shape
    if G <= 0:
        return group_features.new_tensor(0.0)
    flat_feat = group_features.reshape(B * G, D)
    flat_mask = group_mask.reshape(B * G).to(device=flat_feat.device, dtype=torch.bool)
    if not flat_mask.any():
        return group_features.new_tensor(0.0)
    labels_rep = labels.view(B, 1).expand(B, G).reshape(B * G)
    scale = logit_scale * float(max(temperature_scale, 1e-3))
    logits = scale * F.normalize(flat_feat.float(), dim=-1) @ F.normalize(text_prototypes.float(), dim=-1).t()
    return F.cross_entropy(logits[flat_mask], labels_rep[flat_mask].long())


def compute_subset_gain_retrieval_loss(
    oms_output: Dict[str, torch.Tensor],
    subset_outputs: Mapping[str, Dict[str, torch.Tensor]],
    text_prototypes: torch.Tensor,
    labels: torch.Tensor,
    logit_scale: torch.Tensor,
    margin: float = 0.04,
    temperature: float = 0.08,
) -> torch.Tensor:
    """Encourage OMS retrieval score to exceed subset paths on true species.

    Subset logits are detached so this loss cannot manufacture gain by
    degrading O/OM/OS/MS. It only strengthens the OMS feature.
    """
    if not subset_outputs:
        return oms_output["image_feature"].new_tensor(0.0)
    proto = F.normalize(text_prototypes.float(), dim=-1)
    oms_logits = logit_scale * F.normalize(oms_output["image_feature"].float(), dim=-1) @ proto.t()
    target = labels.view(-1, 1)
    oms_true = oms_logits.gather(1, target).squeeze(1)
    subset_true_scores = []
    for subset_output in subset_outputs.values():
        subset_logits = logit_scale * F.normalize(subset_output["image_feature"].detach().float(), dim=-1) @ proto.t()
        subset_true_scores.append(subset_logits.gather(1, target).squeeze(1))
    if not subset_true_scores:
        return oms_output["image_feature"].new_tensor(0.0)
    best_subset = torch.stack(subset_true_scores, dim=0).max(dim=0).values
    return F.softplus((best_subset + float(margin) - oms_true) / float(temperature)).mean() * float(temperature)


def _compute_anchor_loss(
    fused_feature: torch.Tensor,
    optical_global: torch.Tensor,
    labels: torch.Tensor,
    optical_present: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Optional visual anchor loss.

    V25 fuses pure visual features before text alignment, so this is not a
    SemCLIP-space optical anchor. Keep it as an ablation knob, but the default
    should stay 0 unless a validation run proves it helps.
    """
    cos_sim = F.cosine_similarity(fused_feature, optical_global, dim=-1)
    loss = 1.0 - cos_sim
    if optical_present is not None:
        mask = optical_present.to(device=loss.device, dtype=loss.dtype).view(-1)
        return (loss * mask).sum() / mask.sum().clamp_min(1.0)
    return loss.mean()


def compute_total_loss(
    model_output: Dict[str, torch.Tensor],
    text_prototypes: torch.Tensor,
    labels: torch.Tensor,
    hierarchy_maps,
    logit_scale: torch.Tensor,
    clip_weight: float = 0.62,
    rank_weight: float = 0.03,
    anchor_weight: float = 0.0,
    entropy_weight: float = 0.05,
    taxonomy_proto_weight: float = 0.0,
    taxonomy_proto_soft_alpha: float = 0.12,
    prototype_ce_weight: float = 0.0,
    hierarchy_soft_weight: float = 0.0,
    topk_margin_weight: float = 0.0,
    topk_margin_k: int = 5,
    topk_margin: float = 0.04,
) -> Dict[str, torch.Tensor]:
    """Combine bidirectional InfoNCE, prototype retrieval cross-entropy, ranking, anchoring, and entropy losses."""
    image_feat = model_output["image_feature"]
    context_feat = model_output["context_feature"]

    # Bidirectional InfoNCE. Multi-positive targets keep same-species samples positive.
    clip_loss = MultiPositiveInfoNCELoss(multi_positive=True)(
        image_feat,
        context_feat,
        logit_scale,
        labels,
    )

    rank_loss = (
        _compute_rank_loss(image_feat, text_prototypes, labels, hierarchy_maps, logit_scale)
        if rank_weight > 0
        else image_feat.new_tensor(0.0)
    )

    # Visual anchor loss. Disabled by default because the anchor is not an
    # already-aligned SemCLIP optical embedding in this pre-alignment route.
    if anchor_weight > 0:
        optical_present = None
        if "modality_mask" in model_output:
            optical_present = model_output["modality_mask"][:, 0]
        anchor_loss = _compute_anchor_loss(
            image_feat, model_output["optical_global"], labels, optical_present=optical_present,
        )
    else:
        anchor_loss = image_feat.new_tensor(0.0)

    # MoE entropy loss to prevent router collapse.
    entropy_loss = model_output.get("moe_aux_loss", torch.tensor(0.0, device=image_feat.device))

    proto_logits = logit_scale * F.normalize(image_feat.float(), dim=-1) @ F.normalize(text_prototypes.float(), dim=-1).t()
    taxonomy_proto_loss = (
        compute_taxonomy_aware_prototype_loss(
            proto_logits,
            labels,
            hierarchy_maps,
            soft_alpha=taxonomy_proto_soft_alpha,
        )
        if taxonomy_proto_weight > 0
        else image_feat.new_tensor(0.0)
    )
    prototype_ce_loss = (
        F.cross_entropy(proto_logits, labels)
        if prototype_ce_weight > 0
        else image_feat.new_tensor(0.0)
    )
    hierarchy_soft_loss = (
        compute_hierarchy_soft_retrieval_loss(proto_logits, labels, hierarchy_maps)
        if hierarchy_soft_weight > 0
        else image_feat.new_tensor(0.0)
    )
    topk_margin_loss = (
        compute_topk_margin_loss(proto_logits, labels, topk=topk_margin_k, margin=topk_margin)
        if topk_margin_weight > 0
        else image_feat.new_tensor(0.0)
    )

    total = (
        clip_weight * clip_loss
        + taxonomy_proto_weight * taxonomy_proto_loss
        + prototype_ce_weight * prototype_ce_loss
        + hierarchy_soft_weight * hierarchy_soft_loss
        + topk_margin_weight * topk_margin_loss
        + rank_weight * rank_loss
        + anchor_weight * anchor_loss
        + entropy_weight * entropy_loss
    )

    return {
        "total": total,
        "clip": clip_loss,
        "taxonomy_proto": taxonomy_proto_loss,
        "prototype_ce": prototype_ce_loss,
        "hierarchy_soft": hierarchy_soft_loss,
        "topk_margin": topk_margin_loss,
        "rank": rank_loss,
        "anchor": anchor_loss,
        "entropy": entropy_loss,
    }


def compute_missing_consistency_loss(
    student_output: Dict[str, torch.Tensor],
    teacher_output: Dict[str, torch.Tensor],
    text_prototypes: torch.Tensor,
    logit_scale: torch.Tensor,
    modality_mask: torch.Tensor,
    temperature: float = 2.0,
) -> torch.Tensor:
    """Encourage predictions from incomplete modality sets to remain consistent with the full-modality output."""
    mask = (modality_mask.float().sum(dim=1) < 2.999).to(student_output["image_feature"].dtype)
    if mask.sum().item() <= 0:
        return student_output["image_feature"].new_tensor(0.0)
    proto = F.normalize(text_prototypes.float(), dim=-1)
    student_logits = logit_scale * F.normalize(student_output["image_feature"].float(), dim=-1) @ proto.t()
    teacher_logits = logit_scale * F.normalize(teacher_output["image_feature"].detach().float(), dim=-1) @ proto.t()
    temp = float(temperature)
    per_sample = F.kl_div(
        F.log_softmax(student_logits / temp, dim=-1),
        F.softmax(teacher_logits / temp, dim=-1),
        reduction="none",
    ).sum(dim=-1) * (temp * temp)
    return (per_sample * mask).sum() / mask.sum().clamp_min(1.0)


def _linear_warmup_factor(epoch: int, start_epoch: int, warmup_epochs: int) -> float:
    """Return [0,1] factor for epoch-level staged CLIP alignment."""
    start = max(0, int(start_epoch))
    length = max(0, int(warmup_epochs))
    if epoch < start:
        return 0.0
    if length <= 0:
        return 1.0
    return min(1.0, max(0.0, (epoch - start + 1) / float(length)))


def _linear_decay_value(epoch: int, start: float, end: float, epochs: int) -> float:
    """Epoch-level linear decay from start to end."""
    length = int(max(0, epochs))
    if length <= 1:
        return float(end)
    progress = min(max(epoch / float(length - 1), 0.0), 1.0)
    return float(start) + (float(end) - float(start)) * progress


def set_stageb_alignment_schedule(
    model: ForestCLIPOCMRFV25,
    train_dataset: ForestFusionDataset,
    epoch: int,
    args: argparse.Namespace,
) -> Dict[str, float]:
    """Schedule geo/auxiliary constraints after fused visual-text calibration.

    Stage B starts from fused visual tokens that are not yet guaranteed to live
    in the frozen SemCLIP text/context space.  The first epochs therefore keep
    the objective close to pure fused-visual CLIP alignment, then ramp image-side
    27Geo, rank/top-k/subset/missing/score-guidance terms to their configured
    values.  This reduces the chance that a strong Optical-SemCLIP geo/text
    prior overwhelms the newly trained fusion encoder at initialization.
    """
    geo_factor = _linear_warmup_factor(
        epoch,
        args.geo_warmup_start_epoch,
        args.geo_warmup_epochs,
    )
    aux_factor = _linear_warmup_factor(
        epoch,
        args.aux_loss_warmup_start_epoch,
        args.aux_loss_warmup_epochs,
    )
    missing_factor = _linear_warmup_factor(
        epoch,
        args.missing_warmup_start_epoch,
        args.missing_warmup_epochs,
    )
    setattr(model, "geo_fusion_weight", geo_factor)
    if float(getattr(args, "optical_output_skip_schedule_epochs", 0)) > 0:
        skip = _linear_decay_value(
            epoch,
            float(args.optical_output_skip_start),
            float(args.optical_output_skip_end),
            int(args.optical_output_skip_schedule_epochs),
        )
        setattr(model, "optical_output_skip", max(0.0, min(skip, 0.5)))
    if hasattr(train_dataset, "p_drop"):
        train_dataset.p_drop = float(args.modality_dropout_p) * missing_factor
    if hasattr(train_dataset, "double_drop_p"):
        train_dataset.double_drop_p = float(args.double_drop_p) * missing_factor
    if hasattr(train_dataset, "ensure_at_least"):
        train_dataset.ensure_at_least = int(args.ensure_at_least)
    return {
        "geo_factor": float(geo_factor),
        "aux_factor": float(aux_factor),
        "missing_factor": float(missing_factor),
        "optical_output_skip": float(getattr(model, "optical_output_skip", 0.0)),
        "modality_dropout_p": float(getattr(train_dataset, "p_drop", 0.0)),
        "double_drop_p": float(getattr(train_dataset, "double_drop_p", 0.0)),
    }


def set_model_score_guidance_strength(
    model: ForestCLIPOCMRFV25,
    strength: float,
) -> Dict[str, Optional[float]]:
    """Set score-guidance strength on all fusion gates that cache it."""
    targets = [model]
    for name in ("aux_gate", "reliability_gate"):
        module = getattr(model, name, None)
        if module is not None:
            targets.append(module)
    previous: Dict[str, Optional[float]] = {}
    value = float(max(0.0, min(1.0, strength)))
    for idx, module in enumerate(targets):
        key = "model" if idx == 0 else ("aux_gate" if module is getattr(model, "aux_gate", None) else "reliability_gate")
        previous[key] = (
            float(getattr(module, "score_guidance_strength"))
            if hasattr(module, "score_guidance_strength") else None
        )
        if hasattr(module, "score_guidance_strength"):
            module.score_guidance_strength = value
    return previous


def restore_model_score_guidance_strength(
    model: ForestCLIPOCMRFV25,
    previous: Mapping[str, Optional[float]],
) -> None:
    """Restore score-guidance strengths saved by set_model_score_guidance_strength."""
    mapping = {
        "model": model,
        "aux_gate": getattr(model, "aux_gate", None),
        "reliability_gate": getattr(model, "reliability_gate", None),
    }
    for key, value in previous.items():
        module = mapping.get(key)
        if module is not None and value is not None and hasattr(module, "score_guidance_strength"):
            module.score_guidance_strength = float(value)


def load_visual_warmup_checkpoint(
    model: ForestCLIPOCMRFV25,
    ckpt_path: str,
    device: torch.device,
) -> Dict[str, int]:
    """Load Stage A visual-fusion weights, ignoring temporary CE head."""
    if not ckpt_path:
        return {"loaded": 0, "skipped": 0}
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Visual warmup checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt.get("model_state_dict", ckpt)
    if not isinstance(state, Mapping):
        raise ValueError(f"Unexpected visual warmup checkpoint format: {ckpt_path}")
    source_config = ckpt.get("config", {}) if isinstance(ckpt, Mapping) else {}
    source_missing_adapter = None
    if isinstance(source_config, Mapping):
        for key in ("enable_missing_adapter", "use_missing_adapter"):
            if key in source_config:
                source_missing_adapter = bool(source_config[key])
                break
    target_missing_adapter = getattr(model, "missing_adapter", None) is not None
    if source_missing_adapter is not None and source_missing_adapter != target_missing_adapter:
        raise RuntimeError(
            "Stage-A/Stage-B missing-adapter architecture mismatch: "
            f"checkpoint={source_missing_adapter}, model={target_missing_adapter}. "
            "OMS-only Stage-A checkpoints must use use_missing_adapter=false in Stage-B; "
            "missing-aware checkpoints must use use_missing_adapter=true."
        )
    current = model.state_dict()
    loadable = {
        key: value
        for key, value in state.items()
        if key in current and isinstance(value, torch.Tensor) and tuple(current[key].shape) == tuple(value.shape)
    }
    msg = model.load_state_dict(loadable, strict=False)
    stageb_prefixes = tuple(getattr(model, "alignment_trainable_prefixes", ()))
    allowed_missing_prefixes = (
        "context_encoder.",
        "clip_projector.",
        "logit_scale",
        *stageb_prefixes,
    )
    missing_core = [
        key for key in msg.missing_keys
        if not key.startswith(allowed_missing_prefixes)
    ]
    if missing_core:
        raise RuntimeError(
            "Stage-A visual fusion checkpoint did not initialize the full fusion core: "
            f"{missing_core[:12]}"
        )
    return {
        "loaded": len(loadable) - len(msg.unexpected_keys),
        "skipped": len(state) - len(loadable),
        "missing": len(msg.missing_keys),
        "missing_core": len(missing_core),
        "source_missing_adapter": source_missing_adapter,
        "target_missing_adapter": target_missing_adapter,
    }


def load_stagea_encoder_checkpoint(
    encoders: Mapping[str, nn.Module],
    ckpt_path: str,
    device: torch.device,
) -> Dict[str, Dict[str, int]]:
    """Load optional low-LR Stage A encoder states into Stage B encoders."""
    if not ckpt_path or not os.path.exists(ckpt_path):
        return {}
    ckpt = torch.load(ckpt_path, map_location=device)
    state_dicts = ckpt.get("encoder_state_dicts") if isinstance(ckpt, Mapping) else None
    if not isinstance(state_dicts, Mapping):
        return {}
    report: Dict[str, Dict[str, int]] = {}
    for mod, state in state_dicts.items():
        if mod not in encoders or not isinstance(state, Mapping):
            continue
        current = encoders[mod].state_dict()
        loadable = {
            key: value
            for key, value in state.items()
            if key in current
            and isinstance(value, torch.Tensor)
            and tuple(current[key].shape) == tuple(value.shape)
        }
        msg = encoders[mod].load_state_dict(loadable, strict=False)
        report[mod] = {
            "loaded": len(loadable) - len(msg.unexpected_keys),
            "shape_or_name_skipped": len(state) - len(loadable),
            "missing": len(msg.missing_keys),
            "unexpected": len(msg.unexpected_keys),
        }
    return report


def build_stagea_ce_aux_head(
    ckpt_path: Optional[str],
    class_counts: Mapping[str, int],
    common_dim: int,
    device: torch.device,
    *,
    required: bool = False,
) -> Optional[StageBCEAuxHead]:
    """Load the frozen Stage-A cosine head for Stage-B CE auxiliary loss."""
    if not ckpt_path:
        if required:
            raise ValueError("Stage-A CE auxiliary is enabled but --visual_warmup_ckpt is empty.")
        return None
    if not os.path.exists(ckpt_path):
        if required:
            raise FileNotFoundError(f"Stage-A CE auxiliary checkpoint not found: {ckpt_path}")
        return None
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("head_state_dict") if isinstance(ckpt, Mapping) else None
    if not isinstance(state, Mapping):
        if required:
            raise ValueError(f"Stage-A checkpoint has no head_state_dict: {ckpt_path}")
        return None
    head = StageBCEAuxHead(class_counts, dim=common_dim).to(device)
    msg = head.load_state_dict(state, strict=False)
    missing = [k for k in msg.missing_keys if k.startswith("prototypes.") or k == "logit_scale"]
    unexpected = [k for k in msg.unexpected_keys if k != "smt_class_logit"]
    if missing or unexpected:
        detail = f"missing={missing[:5]} unexpected={unexpected[:5]}"
        if required:
            raise ValueError(f"Stage-A CE auxiliary head is incompatible with Stage B: {detail}")
        print(f"  [WARN] Stage-A CE auxiliary head skipped: {detail}")
        return None
    head.eval()
    for param in head.parameters():
        param.requires_grad_(False)
    return head


def load_context_encoder_and_logit_scale(
    model: ForestCLIPOCMRFV25,
    context_ckpt: str,
    *,
    context_init_source: str = "ggt_base",
    logit_scale_init: str = "reset",
    logit_scale_value: float = 0.07,
) -> Dict[str, object]:
    """Initialize frozen text/context prototypes and safely calibrate temperature.

    Formal fusion should align to a modality-neutral GGT text/context space.
    Loading a single-modal SemCLIP checkpoint is kept as an explicit ablation,
    because those checkpoints may contain a tiny modality-specific context_ln
    calibration even when the GGT text/geo towers were frozen.
    """
    source = str(context_init_source or "ggt_base").lower()
    if source not in {"ggt_base", "modality_neutral", "semclip_ckpt"}:
        raise ValueError(
            f"Unsupported context_init_source={context_init_source}. "
            "Use ggt_base/modality_neutral/semclip_ckpt."
        )
    if source == "semclip_ckpt" and not os.path.exists(context_ckpt):
        raise FileNotFoundError(
            "Context SemCLIP checkpoint requested but not found: "
            f"{context_ckpt}"
        )
    report: Dict[str, object] = {
        "context_init_source": source,
        "context_checkpoint": context_ckpt if source == "semclip_ckpt" else None,
        "context_loaded": 0,
        "context_missing": 0,
        "logit_scale_source": "model_default",
        "loaded_logit_scale_param": None,
        "final_logit_scale_param": float(model.logit_scale.detach().cpu()),
        "final_temperature": float(1.0 / model.logit_scale.detach().exp().clamp_min(1e-6).cpu()),
    }
    state = None
    loaded_scale = None

    if source == "semclip_ckpt":
        print(f"  Loading context encoder from single-modal SemCLIP checkpoint: {context_ckpt}")
        ckpt = torch.load(context_ckpt, map_location="cpu")
        state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        if not isinstance(state, dict):
            state = None

        if isinstance(state, dict):
            ctx_state = {}
            for key, value in state.items():
                if key.startswith("context_encoder."):
                    ctx_state[key.replace("context_encoder.", "", 1)] = value
            if ctx_state:
                msg = model.context_encoder.load_state_dict(ctx_state, strict=False)
                loaded = len(ctx_state) - len(msg.unexpected_keys)
                report["context_loaded"] = loaded
                report["context_missing"] = len(msg.missing_keys)
                print(f"    context_encoder: loaded {loaded} params (missing={len(msg.missing_keys)})")

            loaded_scale = state.get("logit_scale")
            if isinstance(loaded_scale, torch.Tensor):
                report["loaded_logit_scale_param"] = float(loaded_scale.detach().cpu())
    else:
        print("  Context encoder source: modality-neutral GGT base (no single-modal SemCLIP context load)")

    mode = str(logit_scale_init or "reset").lower()
    with torch.no_grad():
        if mode in {"load", "copy", "optical"} and isinstance(loaded_scale, torch.Tensor):
            model.logit_scale.copy_(loaded_scale)
            report["logit_scale_source"] = "loaded_from_context_ckpt"
        elif mode in {"reset", "clip_default"}:
            temperature = max(float(logit_scale_value), 1e-4)
            model.logit_scale.fill_(math.log(1.0 / temperature))
            report["logit_scale_source"] = f"reset_temperature_{temperature:g}"
        elif mode in {"keep", "model_default"}:
            report["logit_scale_source"] = "kept_model_default"
        else:
            raise ValueError(
                f"Unsupported logit_scale_init={logit_scale_init}. "
                "Use reset/load/keep."
            )
    report["final_logit_scale_param"] = float(model.logit_scale.detach().cpu())
    report["final_temperature"] = float(1.0 / model.logit_scale.detach().exp().clamp_min(1e-6).cpu())
    print(
        "    logit_scale: "
        f"loaded={report['loaded_logit_scale_param']} "
        f"source={report['logit_scale_source']} "
        f"param={report['final_logit_scale_param']:.4f} "
        f"temperature={report['final_temperature']:.4f}"
    )
    return report


def stagea_ce_aux_weight_for_epoch(args: argparse.Namespace, epoch: int) -> float:
    """Decaying Stage-A CE auxiliary weight for Stage-B CLIP training."""
    start = float(max(0.0, getattr(args, "stagea_ce_aux_weight", 0.0)))
    if start <= 0:
        return 0.0
    start_epoch = int(max(0, getattr(args, "stagea_ce_aux_start_epoch", 0)))
    if epoch < start_epoch:
        return 0.0
    total_epochs = max(1, int(getattr(args, "epochs", 1)))
    decay_epochs = int(getattr(args, "stagea_ce_aux_decay_epochs", 0))
    if decay_epochs <= 0:
        decay_epochs = max(1, total_epochs - start_epoch)
    progress = min(max((epoch - start_epoch) / float(max(decay_epochs - 1, 1)), 0.0), 1.0)
    end = float(max(0.0, getattr(args, "stagea_ce_aux_final_weight", 0.0)))
    schedule = str(getattr(args, "stagea_ce_aux_schedule", "cosine") or "cosine").lower()
    if schedule == "linear":
        factor = 1.0 - progress
    elif schedule == "constant":
        factor = 1.0
    else:
        factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    return end + (start - end) * factor


def set_alignment_phase_trainability(
    model: ForestCLIPOCMRFV25,
    freeze_fusion_core: bool,
    semantic_adapter: bool = True,
    unfreeze_last_blocks: int = 0,
) -> Dict[str, int]:
    """Control Stage B trainability.

    Stage B is the formal CLIP route. By default V25 trains the OCMRF fusion
    module directly with CLIP retrieval losses, like replacing a single-modal
    image encoder with a fused image encoder. The semantic-adapter mode remains
    available only for conservative ablations.
    """
    model_alignment_prefixes = getattr(model, "alignment_trainable_prefixes", None)
    always_train_prefixes = tuple(model_alignment_prefixes) if model_alignment_prefixes else (
        "clip_projector.",
        "aux_gate.",
        "output_fusion.",
        "branch_refine.",
        "out_ln.",
        "logit_scale",
        "image_geo_fusion.",
        "geo_residual_scale",
        "geo_mlp.",
        "modality_embed.",
        "scale_embed.",
        "msi_spectral_global_proj.",
        "msi_decur_global_proj.",
    )
    adapter_needles = (
        ".res_proj_m.",
        ".res_proj_s.",
        ".res_proj_pair.",
    )
    num_blocks = len(getattr(model, "blocks", []))
    total = trainable = 0
    for name, param in model.named_parameters():
        total += param.numel()
        if hasattr(model, "is_inactive_fusion_parameter") and model.is_inactive_fusion_parameter(name):
            param.requires_grad_(False)
        elif name.startswith("context_encoder."):
            param.requires_grad_(False)
        elif semantic_adapter:
            train = name == "logit_scale" or name.startswith(always_train_prefixes)
            if model_alignment_prefixes is None:
                train = train or any(needle in name for needle in adapter_needles)
            if int(unfreeze_last_blocks) > 0 and name.startswith("blocks."):
                parts = name.split(".")
                if len(parts) > 1 and parts[1].isdigit():
                    block_idx = int(parts[1])
                    train = train or block_idx >= max(0, num_blocks - int(unfreeze_last_blocks))
            param.requires_grad_(train)
        elif freeze_fusion_core:
            param.requires_grad_(name == "logit_scale" or name.startswith(always_train_prefixes))
        else:
            param.requires_grad_(True)
        if param.requires_grad:
            trainable += param.numel()
    return {"total": total, "trainable": trainable}


def refresh_optimizer_param_groups(
    optimizer: torch.optim.Optimizer,
    model: ForestCLIPOCMRFV25,
    encoders: Mapping[str, nn.Module],
    args: argparse.Namespace,
) -> None:
    """Refresh optimizer groups after phase-based trainability changes."""
    groups = [
        {
            "params": [p for p in model.parameters() if p.requires_grad],
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "name": "fusion",
        }
    ]
    encoder_geo_lr = float(getattr(args, "encoder_geo_lr", 0.0))
    for mod, lr in (
        ("optical", args.optical_encoder_lr),
        ("msi", args.msi_encoder_lr),
        ("sar", args.sar_encoder_lr),
    ):
        geo_params: List[nn.Parameter] = []
        if encoder_geo_lr > 0:
            geo_module = getattr(encoders[mod], "geo_mlp", None)
            if geo_module is not None:
                geo_params = [p for p in geo_module.parameters() if p.requires_grad]
        geo_param_ids = {id(p) for p in geo_params}
        params = [
            p for p in encoders[mod].parameters()
            if p.requires_grad and id(p) not in geo_param_ids
        ]
        if params:
            groups.append({
                "params": params,
                "lr": lr,
                "weight_decay": args.encoder_weight_decay,
                "name": f"{mod}_encoder",
            })
        if geo_params:
            groups.append({
                "params": geo_params,
                "lr": encoder_geo_lr,
                "weight_decay": args.encoder_weight_decay,
                "name": f"{mod}_encoder_geo",
            })
    defaults = optimizer.defaults
    optimizer.param_groups[:] = []
    for group in groups:
        merged = dict(defaults)
        merged.update(group)
        optimizer.param_groups.append(merged)


# ═══════════════════════════════════════════════════════════════
# 4. Evaluate.
# ═══════════════════════════════════════════════════════════════

@torch.no_grad()
def evaluate_retrieval(
    model: ForestCLIPOCMRFV25,
    dataloader: DataLoader,
    encoders: Dict[str, nn.Module],
    text_prototypes: Dict[str, torch.Tensor],
    device: torch.device,
    mappings: Mapping[str, Mapping[str, int]],
    hierarchy_maps: Mapping[str, torch.Tensor],
    species_profiles: Optional[Mapping[str, object]] = None,
    subsets: Optional[List[str]] = None,
    score_lookup: Optional[ScoreLogitLookup] = None,
    score_args: Optional[argparse.Namespace] = None,
    score_guidance_active: Optional[bool] = None,
    score_guidance_strength_factor: float = 1.0,
    encoder_use_geo: bool = False,
    return_diagnostics: bool = False,
    stagea_ce_head: Optional[StageBCEAuxHead] = None,
    semantic_logit_weight: float = 1.0,
    oms_score_dump: Optional[str] = None,
) -> Dict[str, Dict[str, float]]:
    """CLIP retrieval eval with formal species-derived hierarchy metrics."""
    model.eval()
    for enc in encoders.values():
        enc.eval()

    score_dump_ids, score_dump_labels, score_dump_scores = [], [], []
    eval_subsets = subsets or ["OMS"]
    buckets = {
        subset: {level: {"top1": 0, "top5": 0, "total": 0} for level in MODEL_LEVELS}
        for subset in eval_subsets
    }
    clean_buckets = {
        subset: {level: {"top1": 0, "top5": 0, "total": 0} for level in MODEL_LEVELS}
        for subset in eval_subsets
    } if return_diagnostics else {}
    group_buckets = {
        subset: {
            group: {"top1": 0, "top5": 0, "total": 0}
            for group in GROUP_QUERY_NAMES
        }
        for subset in eval_subsets
    } if return_diagnostics else {}
    species_proto = text_prototypes["species"].to(device)
    base_score_guidance_strength = float(getattr(model, "score_guidance_strength", 0.0))
    score_guidance_state = set_model_score_guidance_strength(
        model,
        base_score_guidance_strength * float(score_guidance_strength_factor),
    )

    try:
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="eval", leave=False):
                feats = extract_encoder_features(encoders, batch, device, use_geo=encoder_use_geo)

                # Build the modality mask directly from the dataset output.
                B = feats["optical"]["global_feature"].size(0)
                raw_mask = batch.get("modality_mask")
                if raw_mask is not None:
                    modality_mask = raw_mask.float().to(device)
                else:
                    modality_mask = torch.ones(B, 3, device=device)

                geo = batch.get("geo", batch.get("aux_data"))
                geo_mask = batch.get("geo_mask", batch.get("aux_mask"))
                if isinstance(geo, torch.Tensor):
                    geo = geo.to(device)
                if isinstance(geo_mask, torch.Tensor):
                    geo_mask = geo_mask.to(device)

                rows = rows_from_batch(batch)
                labels = labels_from_rows(rows, mappings, device)
                score_logits = None
                use_score_guidance = (
                    bool(getattr(score_args, "score_guidance_enabled", False))
                    if score_guidance_active is None else bool(score_guidance_active)
                )
                use_score_residual = bool(getattr(score_args, "score_residual_enabled", False)) if score_args is not None else False
                if score_lookup is not None and score_args is not None and (use_score_guidance or use_score_residual):
                    score_logits = score_lookup.batch_logits(rows, device)

                for subset in eval_subsets:
                    subset_mask = apply_subset_mask(modality_mask, subset)
                    score_prior = _score_prior_for_subset(score_logits, subset_mask, score_args) if score_logits is not None else None
                    out = model.encode_image(
                        feats["optical"], feats["msi"], feats["sar"],
                        geo=geo, geo_mask=geo_mask,
                        modality_mask=subset_mask,
                        score_prior=score_prior,
                    )
                    # CLIP subclasses train through forward(), which applies a
                    # semantic projector after encode_image(). Evaluation must
                    # use the same representation instead of silently scoring
                    # the pre-alignment fusion feature against text prototypes.
                    if "semantic_visual_feature" in out:
                        out["image_feature"] = F.normalize(out["semantic_visual_feature"], dim=-1)
                    elif hasattr(model, "project_semantic"):
                        raw_feature = out["image_feature"]
                        out["pre_clip_image_feature"] = raw_feature
                        out["pre_geo_image_feature"] = raw_feature
                        out["image_feature"] = model.project_semantic(raw_feature)
                    elif hasattr(model, "clip_projector"):
                        raw_feature = out["image_feature"]
                        out["pre_clip_image_feature"] = raw_feature
                        out["pre_geo_image_feature"] = raw_feature
                        out["image_feature"] = F.normalize(model.clip_projector(raw_feature), dim=-1)
                    image_feat = out["image_feature"]
                    feature_scores = F.normalize(image_feat, dim=-1) @ species_proto.t()
                    species_scores = apply_score_residual_to_logits(
                        feature_scores,
                        score_logits,
                        score_prior,
                        subset_mask,
                        score_args,
                        enabled=use_score_residual,
                        weight_factor=score_guidance_strength_factor,
                    )
                    if stagea_ce_head is not None:
                        visual_feature = out.get("pre_clip_image_feature", out.get("pre_geo_image_feature", image_feat))
                        visual_scores = stagea_ce_head(visual_feature)["species"].float()
                        semantic_scores = species_scores.float()
                        semantic_scores = semantic_scores - semantic_scores.mean(dim=-1, keepdim=True)
                        semantic_scores = semantic_scores / semantic_scores.std(dim=-1, keepdim=True).clamp_min(1e-4)
                        species_scores = visual_scores + (
                            float(semantic_logit_weight)
                            * visual_scores.std(dim=-1, keepdim=True).clamp_min(1e-4)
                            * semantic_scores
                        )
                    if return_diagnostics:
                        update_species_derived_metrics(
                            clean_buckets[subset],
                            feature_scores,
                            labels,
                            hierarchy_maps,
                        )
                        group_features = out.get("group_query_features")
                        group_mask = out.get("group_query_mask")
                        if group_features is not None and group_mask is not None:
                            group_features = group_features.to(device=device)
                            group_mask = group_mask.to(device=device)
                            if group_features.size(-1) != species_proto.size(-1):
                                if not hasattr(model, "project_semantic"):
                                    raise RuntimeError(
                                        "Group-query/text dimension mismatch without a semantic projector: "
                                        f"{group_features.size(-1)} != {species_proto.size(-1)}"
                                    )
                                group_features = model.project_semantic(group_features)
                            group_logits = F.normalize(group_features.float(), dim=-1) @ species_proto.float().t()
                            for group_idx, group_name in enumerate(GROUP_QUERY_NAMES[: group_logits.size(1)]):
                                valid = group_mask[:, group_idx].to(dtype=torch.bool)
                                if valid.any():
                                    update_species_topk_bucket(
                                        group_buckets[subset][group_name],
                                        group_logits[valid, group_idx, :],
                                        labels["species"][valid],
                                    )
                    if oms_score_dump and subset == "OMS":
                        score_dump_ids.extend(str(row["sample_id"]).strip() for row in rows)
                        score_dump_labels.append(labels["species"].cpu())
                        score_dump_scores.append(species_scores.detach().float().cpu())
                    update_species_derived_metrics(
                        buckets[subset],
                        species_scores,
                        labels,
                        hierarchy_maps,
                    )
    finally:
        restore_model_score_guidance_strength(model, score_guidance_state)

    if oms_score_dump:
        torch.save({"sample_ids": score_dump_ids, "species_labels": torch.cat(score_dump_labels),
                    "scores": torch.cat(score_dump_scores)}, oms_score_dump)
    metrics = {subset: finalize_metrics(bucket) for subset, bucket in buckets.items()}
    if return_diagnostics:
        clean_metrics = {
            subset: finalize_metrics(bucket)
            for subset, bucket in clean_buckets.items()
        }
        group_metrics = {
            subset: {
                group: finalize_topk_bucket(bucket)
                for group, bucket in group_map.items()
            }
            for subset, group_map in group_buckets.items()
        }
        return {
            "metrics": metrics,
            "clean_metrics": clean_metrics,
            "group_query_metrics": group_metrics,
        }
    return metrics["OMS"] if eval_subsets == ["OMS"] else metrics


@torch.no_grad()
def export_no_geo_semantic_features(
    model: ForestCLIPOCMRFV25,
    dataloader: DataLoader,
    encoders: Dict[str, nn.Module],
    species_prototypes: torch.Tensor,
    device: torch.device,
    output_path: str,
    *,
    split_csv: str,
    source_checkpoint: str,
    visual_source: str,
    text_space_id: str,
    mappings: Mapping[str, Mapping[str, int]],
) -> None:
    """Export deterministic OMS embeddings for independent post-CLIP Geo fusion."""
    from forest_clip.train.geo.semantic_feature_cache import save_semantic_feature_export

    model.eval()
    for encoder in encoders.values():
        encoder.eval()
    dataset = dataloader.dataset
    export_loader = DataLoader(
        dataset,
        batch_size=dataloader.batch_size,
        shuffle=False,
        num_workers=getattr(dataloader, "num_workers", 0),
        collate_fn=dataloader.collate_fn,
        pin_memory=getattr(dataloader, "pin_memory", False),
        drop_last=False,
    )
    old_training = getattr(dataset, "training", None)
    old_augment = getattr(dataset, "train_augment", None)
    old_drop = getattr(dataset, "p_drop", None)
    old_double_drop = getattr(dataset, "double_drop_p", None)
    if old_training is not None:
        dataset.training = False
    if old_augment is not None:
        dataset.train_augment = False
    if old_drop is not None:
        dataset.p_drop = 0.0
    if old_double_drop is not None:
        dataset.double_drop_p = 0.0
    sample_ids, features, labels = [], [], []
    try:
        for batch in tqdm(export_loader, desc="export-semantic", leave=False):
            encoder_features = extract_encoder_features(encoders, batch, device, use_geo=False)
            batch_size = encoder_features["optical"]["global_feature"].size(0)
            modality_mask = torch.ones(batch_size, 3, device=device)
            output = model.encode_image(
                encoder_features["optical"], encoder_features["msi"], encoder_features["sar"],
                geo=None, geo_mask=None, modality_mask=modality_mask, score_prior=None,
            )
            from forest_clip.train.geo.semantic_feature_cache import validate_no_geo_semantic_output
            visual = validate_no_geo_semantic_output(output)
            if visual.size(1) != 512:
                raise RuntimeError(f"Geo export requires 512-D SemAlign features, got {visual.size(1)}")
            rows = rows_from_batch(batch)
            ids = [str(row.get("sample_id", "")).strip() for row in rows]
            if any(not sample_id for sample_id in ids):
                raise RuntimeError("Semantic export encountered an empty sample ID")
            sample_ids.extend(ids)
            features.append(visual.detach().cpu())
            labels.append(labels_from_rows(rows, mappings, torch.device("cpu"))["species"])
    finally:
        if old_training is not None:
            dataset.training = old_training
        if old_augment is not None:
            dataset.train_augment = old_augment
        if old_drop is not None:
            dataset.p_drop = old_drop
        if old_double_drop is not None:
            dataset.double_drop_p = old_double_drop
    save_semantic_feature_export(
        output_path,
        sample_ids=sample_ids,
        visual_features=torch.cat(features, dim=0),
        text_prototypes=species_prototypes,
        visual_source=visual_source,
        text_space_id=text_space_id,
        source_checkpoint=source_checkpoint,
        split_csv=split_csv,
        species_labels=torch.cat(labels, dim=0),
    )


# ═══════════════════════════════════════════════════════════════
# 5. Run the training loop.
# ═══════════════════════════════════════════════════════════════

def train_epoch(
    model: ForestCLIPOCMRFV25,
    train_loader: DataLoader,
    encoders: Dict[str, nn.Module],
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    text_prototypes: Dict[str, torch.Tensor],
    device: torch.device,
    hierarchy_maps,
    clip_weight: float = 0.62,
    rank_weight: float = 0.03,
    anchor_weight: float = 0.0,
    entropy_weight: float = 0.05,
    taxonomy_proto_weight: float = 0.0,
    taxonomy_proto_soft_alpha: float = 0.12,
    prototype_ce_weight: float = 0.0,
    hierarchy_soft_weight: float = 0.0,
    topk_margin_weight: float = 0.0,
    topk_margin_k: int = 5,
    topk_margin: float = 0.04,
    subset_gain_weight: float = 0.0,
    subset_gain_margin: float = 0.04,
    subset_gain_temperature: float = 0.08,
    subset_gain_subsets: str = "O,OM,OS,MS",
    missing_consistency_weight: float = 0.0,
    missing_consistency_temperature: float = 2.0,
    score_lookup: Optional[ScoreLogitLookup] = None,
    score_guidance_enabled: bool = False,
    score_guidance_strength_factor: float = 1.0,
    score_prior_temperature: float = 0.35,
    score_teacher_mode: str = "prior",
    score_teacher_fixed_weights: str = "1.0,0.45,0.05",
    score_teacher_prior_mix: float = 0.0,
    score_distill_weight: float = 0.0,
    score_distill_temperature: float = 2.0,
    score_residual_enabled: bool = False,
    score_residual_weight: float = 0.0,
    score_residual_temperature: float = 0.75,
    score_residual_mode: str = "logprob",
    score_residual_confidence_gate: bool = False,
    score_residual_entropy_center: float = 0.72,
    score_residual_entropy_width: float = 0.12,
    score_residual_margin_center: float = 0.035,
    score_residual_margin_width: float = 0.020,
    score_residual_min_gate: float = 0.25,
    score_residual_ce_weight: float = 0.0,
    score_candidate_rerank_weight: float = 0.0,
    score_candidate_teacher_topk: int = 5,
    score_candidate_student_topk: int = 5,
    score_candidate_temperature: float = 0.10,
    score_candidate_mode: str = "ce",
    score_candidate_margin: float = 0.025,
    group_query_aux_weight: float = 0.0,
    group_query_aux_temperature_scale: float = 1.0,
    stagea_ce_aux_head: Optional[StageBCEAuxHead] = None,
    stagea_ce_aux_weight: float = 0.0,
    stagea_ce_aux_target: str = "pre_geo",
    stagea_ce_aux_label_smoothing: float = 0.03,
    stagea_ce_aux_species_weight: float = 1.0,
    stagea_ce_aux_genus_weight: float = 0.25,
    stagea_ce_aux_family_weight: float = 0.15,
    stagea_ce_aux_level0_weight: float = 0.05,
    encoder_use_geo: bool = False,
    train_encoders: bool = False,
    grad_clip: float = 1.0,
    grad_accum: int = 1,
    log_interval: int = 20,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
) -> Dict[str, float]:
    model.train()
    for enc in encoders.values():
        if train_encoders and any(p.requires_grad for p in enc.parameters()):
            enc.train()
        else:
            enc.eval()
    base_score_guidance_strength = float(getattr(model, "score_guidance_strength", 0.0))
    score_guidance_state = set_model_score_guidance_strength(
        model,
        base_score_guidance_strength * float(score_guidance_strength_factor),
    )

    running = {
        "clip": 0.0,
        "taxonomy_proto": 0.0,
        "prototype_ce": 0.0,
        "hierarchy_soft": 0.0,
        "topk_margin": 0.0,
        "stagea_ce_aux": 0.0,
        "subset_gain": 0.0,
        "rank": 0.0,
        "anchor": 0.0,
        "entropy": 0.0,
        "missing_consistency": 0.0,
        "score_guidance": 0.0,
        "score_candidate_rerank": 0.0,
        "group_query_aux": 0.0,
        "score_residual_ce": 0.0,
        "total": 0.0,
    }
    steps = 0

    grad_accum = max(1, int(grad_accum))
    optimizer.zero_grad(set_to_none=True)

    for batch_idx, batch in enumerate(tqdm(train_loader, desc="train", leave=False)):
        feats = extract_encoder_features(
            encoders,
            batch,
            device,
            use_geo=encoder_use_geo,
            detach_features=not train_encoders,
        )

        B = feats["optical"]["global_feature"].size(0)
        # Use the dataset-provided modality mask (BoolTensor, True indicates availability).
        raw_mask = batch.get("modality_mask")
        if raw_mask is not None:
            modality_mask = raw_mask.float().to(device)
        else:
            modality_mask = torch.ones(B, 3, device=device)

        geo = batch.get("geo", batch.get("aux_data"))
        geo_mask = batch.get("geo_mask", batch.get("aux_mask"))
        if isinstance(geo, torch.Tensor):
            geo = geo.to(device)
        if isinstance(geo_mask, torch.Tensor):
            geo_mask = geo_mask.to(device)

        rows = rows_from_batch(batch)
        score_args = argparse.Namespace(
            score_guidance_enabled=score_guidance_enabled,
            score_prior_temperature=score_prior_temperature,
            score_teacher_mode=score_teacher_mode,
            score_teacher_fixed_weights=score_teacher_fixed_weights,
            score_teacher_prior_mix=score_teacher_prior_mix,
            score_residual_enabled=score_residual_enabled,
            score_residual_weight=score_residual_weight,
            score_residual_temperature=score_residual_temperature,
            score_residual_mode=score_residual_mode,
            score_residual_confidence_gate=score_residual_confidence_gate,
            score_residual_entropy_center=score_residual_entropy_center,
            score_residual_entropy_width=score_residual_entropy_width,
            score_residual_margin_center=score_residual_margin_center,
            score_residual_margin_width=score_residual_margin_width,
            score_residual_min_gate=score_residual_min_gate,
            score_residual_ce_weight=score_residual_ce_weight,
        )
        needs_score_logits = bool(
            score_guidance_enabled
            or score_distill_weight > 0
            or score_candidate_rerank_weight > 0
            or score_residual_ce_weight > 0
        )
        score_logits = (
            score_lookup.batch_logits(rows, device)
            if score_lookup is not None and needs_score_logits
            else None
        )
        text_data = [
            {
                key: str(r.get(key, "")).strip()
                for key in CSV_LEVELS
            }
            for r in rows
        ]

        amp_enabled = scaler.is_enabled() and device.type == "cuda"
        with autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
            full_teacher_output = None
            if missing_consistency_weight > 0:
                full_mask = torch.ones_like(modality_mask)
                full_score_prior = _score_prior_for_subset(score_logits, full_mask, score_args) if score_logits is not None else None
                with torch.no_grad():
                    full_teacher_output = model(
                        feats["optical"], feats["msi"], feats["sar"],
                        text_data=text_data,
                        aux_data=torch.zeros(B, 27, device=device),
                        aux_mask=torch.zeros(B, 27, device=device, dtype=torch.bool),
                        geo=geo, geo_mask=geo_mask,
                        modality_mask=full_mask,
                        score_prior=full_score_prior,
                    )
            subset_outputs = {}
            if subset_gain_weight > 0:
                subset_names = [s.strip() for s in str(subset_gain_subsets).split(",") if s.strip()]
                for subset_name in subset_names:
                    if subset_name == "OMS":
                        continue
                    subset_mask = apply_subset_mask(torch.ones_like(modality_mask), subset_name)
                    subset_score_prior = _score_prior_for_subset(score_logits, subset_mask, score_args) if score_logits is not None else None
                    with torch.no_grad():
                        subset_outputs[subset_name] = model(
                            feats["optical"], feats["msi"], feats["sar"],
                            text_data=text_data,
                            aux_data=torch.zeros(B, 27, device=device),
                            aux_mask=torch.zeros(B, 27, device=device, dtype=torch.bool),
                            geo=geo, geo_mask=geo_mask,
                            modality_mask=subset_mask,
                            score_prior=subset_score_prior,
                        )
            score_prior = _score_prior_for_subset(score_logits, modality_mask, score_args) if score_logits is not None else None
            model_output = model(
                feats["optical"], feats["msi"], feats["sar"],
                text_data=text_data,
                aux_data=torch.zeros(B, 27, device=device),
                aux_mask=torch.zeros(B, 27, device=device, dtype=torch.bool),
                geo=geo, geo_mask=geo_mask,
                modality_mask=modality_mask,
                score_prior=score_prior,
            )
            labels_batch = labels_from_rows(rows, hierarchy_maps["mappings"], device)
            loss_dict = compute_total_loss(
                model_output,
                text_prototypes["species"].to(device),
                labels_batch["species"].to(device),
                hierarchy_maps,
                model_output["logit_scale"],
                clip_weight=clip_weight,
                rank_weight=rank_weight,
                anchor_weight=anchor_weight,
                entropy_weight=entropy_weight,
                taxonomy_proto_weight=taxonomy_proto_weight,
                taxonomy_proto_soft_alpha=taxonomy_proto_soft_alpha,
                prototype_ce_weight=prototype_ce_weight,
                hierarchy_soft_weight=hierarchy_soft_weight,
                topk_margin_weight=topk_margin_weight,
                topk_margin_k=topk_margin_k,
                topk_margin=topk_margin,
            )
            subset_gain_loss = torch.zeros((), device=device)
            if subset_gain_weight > 0 and subset_outputs:
                subset_gain_loss = compute_subset_gain_retrieval_loss(
                    model_output,
                    subset_outputs,
                    text_prototypes["species"].to(device),
                    labels_batch["species"].to(device),
                    model_output["logit_scale"],
                    margin=subset_gain_margin,
                    temperature=subset_gain_temperature,
                )
                loss_dict["total"] = loss_dict["total"] + subset_gain_weight * subset_gain_loss
            loss_dict["subset_gain"] = subset_gain_loss
            missing_consistency_loss = torch.zeros((), device=device)
            if missing_consistency_weight > 0 and full_teacher_output is not None:
                missing_consistency_loss = compute_missing_consistency_loss(
                    model_output,
                    full_teacher_output,
                    text_prototypes["species"].to(device),
                    model_output["logit_scale"],
                    modality_mask,
                    temperature=missing_consistency_temperature,
                )
                loss_dict["total"] = loss_dict["total"] + missing_consistency_weight * missing_consistency_loss
            loss_dict["missing_consistency"] = missing_consistency_loss
            score_guidance_loss = torch.zeros((), device=device)
            score_candidate_rerank_loss = torch.zeros((), device=device)
            group_query_aux_loss = torch.zeros((), device=device)
            score_residual_loss = torch.zeros((), device=device)
            species_proto = text_prototypes["species"].to(device)
            student_logits = (
                model_output["logit_scale"]
                * F.normalize(model_output["image_feature"].float(), dim=-1)
                @ F.normalize(species_proto.float(), dim=-1).t()
            )
            teacher_logits = None
            if score_distill_weight > 0 and score_logits is not None:
                teacher_logits = _weighted_teacher_logits(
                    score_logits,
                    score_prior,
                    modality_mask,
                    teacher_mode=score_teacher_mode,
                    fixed_weights=score_teacher_fixed_weights,
                    prior_mix=score_teacher_prior_mix,
                )
                score_guidance_loss = score_guidance_kl_loss(
                    student_logits,
                    teacher_logits,
                    temperature=score_distill_temperature,
                )
                loss_dict["total"] = loss_dict["total"] + score_distill_weight * score_guidance_loss
            if score_candidate_rerank_weight > 0 and score_logits is not None:
                if teacher_logits is None:
                    teacher_logits = _weighted_teacher_logits(
                        score_logits,
                        score_prior,
                        modality_mask,
                        teacher_mode=score_teacher_mode,
                        fixed_weights=score_teacher_fixed_weights,
                        prior_mix=score_teacher_prior_mix,
                    )
                score_candidate_rerank_loss = compute_score_candidate_rerank_loss(
                    student_logits,
                    labels_batch["species"].to(device),
                    teacher_logits,
                    teacher_topk=score_candidate_teacher_topk,
                    student_topk=score_candidate_student_topk,
                    temperature=score_candidate_temperature,
                    mode=score_candidate_mode,
                    margin=score_candidate_margin,
                )
                loss_dict["total"] = loss_dict["total"] + score_candidate_rerank_weight * score_candidate_rerank_loss
            if group_query_aux_weight > 0:
                group_query_aux_loss = compute_group_query_aux_loss(
                    model_output,
                    species_proto,
                    labels_batch["species"].to(device),
                    model_output["logit_scale"],
                    temperature_scale=group_query_aux_temperature_scale,
                )
                loss_dict["total"] = loss_dict["total"] + group_query_aux_weight * group_query_aux_loss
            if score_residual_ce_weight > 0 and score_logits is not None:
                score_residual_loss = score_residual_ce_loss(
                    student_logits,
                    labels_batch["species"].to(device),
                    score_logits,
                    score_prior,
                    modality_mask,
                    score_args,
                    enabled=score_residual_enabled,
                    weight_factor=score_guidance_strength_factor,
                )
                loss_dict["total"] = loss_dict["total"] + score_residual_ce_weight * score_residual_loss
            loss_dict["score_guidance"] = score_guidance_loss
            loss_dict["score_candidate_rerank"] = score_candidate_rerank_loss
            loss_dict["group_query_aux"] = group_query_aux_loss
            loss_dict["score_residual_ce"] = score_residual_loss
            stagea_ce_aux_loss = torch.zeros((), device=device)
            if stagea_ce_aux_head is not None and stagea_ce_aux_weight > 0:
                aux_target = str(stagea_ce_aux_target or "pre_geo").lower()
                aux_feature_key = "image_feature" if aux_target in {"final", "post_geo", "geo"} else "pre_geo_image_feature"
                aux_image_feature = model_output.get(aux_feature_key, model_output["image_feature"])
                stagea_logits = stagea_ce_aux_head(aux_image_feature)
                stagea_terms = {
                    "species": F.cross_entropy(
                        stagea_logits["species"].float(),
                        labels_batch["species"].to(device),
                        label_smoothing=stagea_ce_aux_label_smoothing,
                    ),
                    "genus": F.cross_entropy(
                        stagea_logits["genus"].float(),
                        labels_batch["genus"].to(device),
                        label_smoothing=stagea_ce_aux_label_smoothing,
                    ),
                    "family": F.cross_entropy(
                        stagea_logits["family"].float(),
                        labels_batch["family"].to(device),
                        label_smoothing=stagea_ce_aux_label_smoothing,
                    ),
                    "level0": F.cross_entropy(
                        stagea_logits["level0"].float(),
                        labels_batch["level0"].to(device),
                        label_smoothing=stagea_ce_aux_label_smoothing,
                    ),
                }
                stagea_ce_aux_loss = (
                    stagea_ce_aux_species_weight * stagea_terms["species"]
                    + stagea_ce_aux_genus_weight * stagea_terms["genus"]
                    + stagea_ce_aux_family_weight * stagea_terms["family"]
                    + stagea_ce_aux_level0_weight * stagea_terms["level0"]
                )
                loss_dict["total"] = loss_dict["total"] + float(stagea_ce_aux_weight) * stagea_ce_aux_loss
            loss_dict["stagea_ce_aux"] = stagea_ce_aux_loss

        if not torch.isfinite(loss_dict["total"]).item():
            debug_losses = {
                key: (float(value.detach().cpu()) if torch.isfinite(value.detach()).all().item() else str(value.detach().cpu()))
                for key, value in loss_dict.items()
            }
            raise FloatingPointError(f"Non-finite V25 loss at batch {batch_idx}: {debug_losses}")

        scaled_total = loss_dict["total"] / grad_accum
        scaler.scale(scaled_total).backward()
        should_step = ((batch_idx + 1) % grad_accum == 0) or (batch_idx + 1 == len(train_loader))
        if should_step:
            scaler.unscale_(optimizer)
            grad_params = [p for p in model.parameters() if p.requires_grad]
            if train_encoders:
                for enc in encoders.values():
                    grad_params.extend([p for p in enc.parameters() if p.requires_grad])
            torch.nn.utils.clip_grad_norm_(grad_params, grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if scheduler is not None:
                scheduler.step()

        for k in running:
            running[k] += loss_dict[k].item()
        steps += 1

        if batch_idx % log_interval == log_interval - 1:
            avg = {k: v / steps for k, v in running.items()}
            tqdm.write(
                f"  step {batch_idx + 1}: "
                f"total={avg['total']:.4f} clip={avg['clip']:.4f} "
                f"taxproto={avg['taxonomy_proto']:.4f} proto={avg['prototype_ce']:.4f} "
                f"stagea_ce={avg['stagea_ce_aux']:.4f} "
                f"rank={avg['rank']:.4f} "
                f"hsoft={avg['hierarchy_soft']:.4f} topk={avg['topk_margin']:.4f} "
                f"gain={avg['subset_gain']:.4f} miss={avg['missing_consistency']:.4f} "
                f"sg={avg['score_guidance']:.4f} screrank={avg['score_candidate_rerank']:.4f} "
                f"gqaux={avg['group_query_aux']:.4f} sgce={avg['score_residual_ce']:.4f} "
                f"anchor={avg['anchor']:.4f} entropy={avg['entropy']:.4f}"
            )

    restore_model_score_guidance_strength(model, score_guidance_state)
    return {k: v / max(steps, 1) for k, v in running.items()}


def parse_run_args():
    parser = argparse.ArgumentParser(description="ForestCLIP OCMRF V25/V26 formal CLIP training")
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config file.")
    # Paths.
    parser.add_argument("--output_dir", type=str, default=DEFAULT_CKPT_ROOT)
    parser.add_argument("--exp_dir", type=str, default=DEFAULT_EXP_ROOT)
    parser.add_argument("--run_name", type=str, default="V25B-OCMRF-FULLCLIP-GEOGGT")
    parser.add_argument("--train_csv", type=str, default=DEFAULT_TRAIN_CSV)
    parser.add_argument("--val_csv", type=str, default=DEFAULT_VAL_CSV)
    parser.add_argument("--test_csv", type=str, default=DEFAULT_TEST_CSV)
    parser.add_argument("--opt_image_dir", type=str, default=DEFAULT_OPT_IMAGE_DIR)
    parser.add_argument("--msi_image_dir", type=str, default=DEFAULT_MSI_IMAGE_DIR)
    parser.add_argument("--sar_image_dir", type=str, default=DEFAULT_SAR_IMAGE_DIR)
    parser.add_argument("--label_root", type=str, default=DEFAULT_LABEL_ROOT)
    parser.add_argument("--species_profile", type=str, default=DEFAULT_SPECIES_PROFILE)
    parser.add_argument("--context_ckpt", type=str, default=OPTICAL_SEMCLIP_CKPT)
    parser.add_argument(
        "--context_init_source",
        type=str,
        choices=["ggt_base", "modality_neutral", "semclip_ckpt"],
        default="ggt_base",
        help="Formal fusion should use ggt_base; semclip_ckpt is retained as an explicit ablation.",
    )
    parser.add_argument(
        "--encoder_source",
        type=str,
        choices=["pretrained", "purecls_ablation", "semclip_image"],
        default="pretrained",
        help="Formal V25 uses pretrained visual backbones. semclip_image is a pre-aligned fusion ablation.",
    )
    parser.add_argument("--optical_purecls_ckpt", type=str, default=PURECLS_CKPT["optical"])
    parser.add_argument("--msi_purecls_ckpt", type=str, default=PURECLS_CKPT["msi"])
    parser.add_argument("--sar_purecls_ckpt", type=str, default=PURECLS_CKPT["sar"])
    # Training hyperparameters.
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=48)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--encoder_train_mode", choices=["frozen", "light", "same_as_single", "full"], default="frozen")
    parser.add_argument(
        "--encoder_unfreeze_epoch",
        type=int,
        default=1,
        help=(
            "1-indexed epoch when O/M/S encoders start receiving gradients. "
            "Use >1 to let a random fusion/projection head first align to text prototypes."
        ),
    )
    parser.add_argument("--optical_encoder_lr", type=float, default=3.5e-6)
    parser.add_argument("--msi_encoder_lr", type=float, default=7.0e-6)
    parser.add_argument("--sar_encoder_lr", type=float, default=1.2e-5)
    parser.add_argument("--encoder_geo_lr", type=float, default=0.0)
    parser.add_argument("--encoder_weight_decay", type=float, default=0.02)
    parser.add_argument("--encoder_use_geo", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--warmup_epochs", type=int, default=4)
    parser.add_argument("--lr_schedule", type=str, default="cosine")
    parser.add_argument("--early_stopping_patience", type=int, default=12)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--clip_weight", type=float, default=0.62)
    parser.add_argument("--rank_weight", type=float, default=0.03)
    parser.add_argument("--anchor_weight", type=float, default=0.0)
    parser.add_argument("--entropy_weight", type=float, default=0.05)
    parser.add_argument("--taxonomy_proto_weight", type=float, default=0.22)
    parser.add_argument("--taxonomy_proto_soft_alpha", type=float, default=0.12)
    parser.add_argument("--prototype_ce_weight", type=float, default=0.0)
    parser.add_argument("--semantic_logit_weight", type=float, default=0.12)
    parser.add_argument("--hierarchy_soft_weight", type=float, default=0.06)
    parser.add_argument("--topk_margin_weight", type=float, default=0.04)
    parser.add_argument("--topk_margin_k", type=int, default=5)
    parser.add_argument("--topk_margin", type=float, default=0.04)
    parser.add_argument("--subset_gain_weight", type=float, default=0.0)
    parser.add_argument("--subset_gain_margin", type=float, default=0.04)
    parser.add_argument("--subset_gain_temperature", type=float, default=0.08)
    parser.add_argument("--subset_gain_subsets", type=str, default="O,OM,OS,MS")
    parser.add_argument("--missing_consistency_weight", type=float, default=0.08)
    parser.add_argument("--missing_consistency_temperature", type=float, default=2.0)
    parser.add_argument("--val_eval_subsets", type=str, default="OMS")
    parser.add_argument(
        "--final_eval_subsets",
        type=str,
        default="OMS,OM,OS,MS,O,M,S",
        help="Subset list used once after loading the best checkpoint. Keep val_eval_subsets small for fast training.",
    )
    parser.add_argument("--best_top5_weight", type=float, default=0.0)
    parser.add_argument("--best_missing_weight", type=float, default=0.0)
    # Model configuration.
    parser.add_argument("--common_dim", type=int, default=512)
    parser.add_argument("--num_fusion_queries", type=int, default=16)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--num_routed_experts", type=int, default=5)
    parser.add_argument("--token_budget_optical", type=int, default=None)
    parser.add_argument("--token_budget_msi", type=int, default=None)
    parser.add_argument("--token_budget_sar", type=int, default=None)
    parser.add_argument("--use_multilevel_tokens", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--mid_token_budget_optical", type=int, default=12)
    parser.add_argument("--early_token_budget_msi", type=int, default=16)
    parser.add_argument("--mid_token_budget_msi", type=int, default=8)
    parser.add_argument("--mid_token_budget_sar", type=int, default=9)
    parser.add_argument("--early_token_scale_init", type=float, default=0.35)
    parser.add_argument("--mid_token_scale_init", type=float, default=0.45)
    parser.add_argument("--dropout", type=float, default=0.08)
    parser.add_argument("--moe_gate_temperature", type=float, default=1.4)
    parser.add_argument("--moe_gate_dropout", type=float, default=0.05)
    parser.add_argument("--use_global_summary_tokens", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use_pairwise_interaction_tokens", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use_missing_tokens", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--use_missing_completion", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--disable_geo", action="store_true")
    parser.add_argument("--use_geo_tokens", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--use_final_geo_fusion", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--geo_residual_scale_max", type=float, default=0.10)
    parser.add_argument("--no_entropy_reg", action="store_true")
    parser.add_argument("--image_geo_fusion_mode", type=str, default="ggt_concat", choices=["ggt_concat", "residual"])
    parser.add_argument("--prompt_style", type=str, default="sentence")
    parser.add_argument("--text_context_mode", type=str, default="sentence")
    parser.add_argument("--no_moe", action="store_true", help="Dense FFN ablation instead of routed MoE.")
    parser.add_argument("--use_optical_anchor", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--fusion_center",
        type=str,
        default="balanced_bottleneck",
        choices=["optical_carrier", "balanced_bottleneck"],
        help="balanced_bottleneck is the V25/V26 mainline; optical_carrier is a conservative ablation.",
    )
    parser.add_argument("--anchor_residual_init", type=float, default=0.16)
    parser.add_argument("--anchor_residual_max", type=float, default=0.45)
    parser.add_argument("--anchor_optical_bias", type=float, default=2.4)
    parser.add_argument("--anchor_msi_bias", type=float, default=0.15)
    parser.add_argument("--anchor_sar_bias", type=float, default=-0.45)
    parser.add_argument("--use_complementarity_pairwise_gate", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--pairwise_gate_min_scale", type=float, default=0.15)
    parser.add_argument("--pairwise_gate_max_scale", type=float, default=1.35)
    parser.add_argument("--use_mask_conditioned_residual", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--single_residual_max", type=float, default=0.28)
    parser.add_argument("--two_residual_max", type=float, default=0.55)
    parser.add_argument("--full_residual_max", type=float, default=0.80)
    # Missing-modality settings.
    parser.add_argument("--disable_optical", action="store_true")
    parser.add_argument("--disable_msi", action="store_true")
    parser.add_argument("--disable_sar", action="store_true")
    parser.add_argument("--modality_dropout_p", type=float, default=0.18)
    parser.add_argument("--double_drop_p", type=float, default=0.04)
    parser.add_argument("--ensure_at_least", type=int, default=1)
    parser.add_argument("--modality_mask_policy", choices=["bernoulli", "balanced_subsets"], default="bernoulli")
    parser.add_argument("--full_modality_probability", type=float, default=0.50)
    parser.add_argument(
        "--mask_images_on_dropout",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="If false, keep source images loaded while modality_mask simulates missing modalities.",
    )
    # Random seed.
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--log_interval", type=int, default=20)
    parser.add_argument("--eval_interval", type=int, default=5)
    parser.add_argument("--train_augment", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--aug_rotate90_p", type=float, default=0.5)
    parser.add_argument("--aug_hflip_p", type=float, default=0.3)
    parser.add_argument("--aug_vflip_p", type=float, default=0.3)
    parser.add_argument("--aug_optical_jitter", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_val_samples", type=int, default=None)
    parser.add_argument("--max_test_samples", type=int, default=None)
    parser.add_argument("--fp16", action="store_true", default=True)
    parser.add_argument("--no_fp16", action="store_false", dest="fp16")
    # Resume settings.
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--visual_warmup_ckpt", type=str, default=None, help="Load Stage A visual-fusion warmup weights only.")
    parser.add_argument("--require_visual_warmup", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--allow_visual_warmup_init",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Explicit ablation switch. Formal V25/V26 final CLIP runs keep this "
            "false so CE-probe checkpoints cannot initialize the CLIP+geo manifold."
        ),
    )
    parser.add_argument("--freeze_fusion_epochs", type=int, default=0)
    parser.add_argument("--semantic_adapter_tuning", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--semantic_feature_export_dir",
        type=str,
        default="",
        help="Optional directory for deterministic Train/Val/Test no-Geo 512-D SemAlign exports.",
    )
    parser.add_argument("--unfreeze_last_blocks", type=int, default=0)
    parser.add_argument(
        "--logit_scale_init",
        type=str,
        default="reset",
        choices=["reset", "load", "keep"],
        help=(
            "Stage-B temperature init. reset avoids inheriting an optical-only "
            "sharp scale before fused visual features are aligned."
        ),
    )
    parser.add_argument(
        "--logit_scale_value",
        type=float,
        default=0.10,
        help="Temperature used when --logit_scale_init reset.",
    )
    parser.add_argument("--geo_warmup_start_epoch", type=int, default=2)
    parser.add_argument("--geo_warmup_epochs", type=int, default=4)
    parser.add_argument("--aux_loss_warmup_start_epoch", type=int, default=1)
    parser.add_argument("--aux_loss_warmup_epochs", type=int, default=4)
    parser.add_argument("--missing_warmup_start_epoch", type=int, default=4)
    parser.add_argument("--missing_warmup_epochs", type=int, default=4)
    parser.add_argument(
        "--best_start_epoch",
        type=int,
        default=8,
        help="Do not save best checkpoint before staged CLIP/geo/missing warmup is active.",
    )
    parser.add_argument("--fusion_model_version", type=str, default="v25", choices=["v25", "v26", "v27"])
    parser.add_argument("--score_guidance_enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--score_guidance_strength", type=float, default=0.0)
    parser.add_argument("--score_guidance_floor", type=float, default=0.0)
    parser.add_argument("--score_prior_temperature", type=float, default=0.35)
    parser.add_argument(
        "--score_teacher_mode",
        choices=["prior", "fixed_weighted_logit", "fixed_prior_mix", "fixed_weighted_logit_prior_mix"],
        default="prior",
    )
    parser.add_argument("--score_teacher_fixed_weights", type=str, default="1.0,0.45,0.05")
    parser.add_argument("--score_teacher_prior_mix", type=float, default=0.0)
    parser.add_argument("--score_guided_pool_strength", type=float, default=0.0)
    parser.add_argument("--optical_output_skip", type=float, default=0.0)
    parser.add_argument("--optical_output_skip_start", type=float, default=0.0)
    parser.add_argument("--optical_output_skip_end", type=float, default=0.0)
    parser.add_argument("--optical_output_skip_schedule_epochs", type=int, default=0)
    parser.add_argument("--use_grouped_bottleneck", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--grouped_queries_optical", type=int, default=6)
    parser.add_argument("--grouped_queries_msi", type=int, default=4)
    parser.add_argument("--grouped_queries_sar", type=int, default=2)
    parser.add_argument("--grouped_queries_cross", type=int, default=4)
    parser.add_argument("--use_mix_gate", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--fixed_bottleneck_mix", type=float, default=0.75)
    parser.add_argument("--use_alignment_adapter", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--alignment_adapter_scale", type=float, default=0.0)
    parser.add_argument("--score_distill_weight", type=float, default=0.0)
    parser.add_argument("--score_distill_temperature", type=float, default=2.0)
    parser.add_argument("--score_candidate_rerank_weight", type=float, default=0.0)
    parser.add_argument("--score_candidate_teacher_topk", type=int, default=5)
    parser.add_argument("--score_candidate_student_topk", type=int, default=5)
    parser.add_argument("--score_candidate_temperature", type=float, default=1.0)
    parser.add_argument("--score_candidate_mode", choices=["ce", "margin"], default="ce")
    parser.add_argument("--score_candidate_margin", type=float, default=0.025)
    parser.add_argument("--group_query_aux_weight", type=float, default=0.0)
    parser.add_argument("--group_query_aux_temperature_scale", type=float, default=1.0)
    parser.add_argument("--score_residual_enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--score_residual_weight", type=float, default=0.0)
    parser.add_argument("--score_residual_temperature", type=float, default=0.75)
    parser.add_argument(
        "--score_residual_mode",
        choices=["none", "logprob", "prob_centered", "zscore"],
        default="logprob",
    )
    parser.add_argument("--score_residual_confidence_gate", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--score_residual_entropy_center", type=float, default=0.72)
    parser.add_argument("--score_residual_entropy_width", type=float, default=0.12)
    parser.add_argument("--score_residual_margin_center", type=float, default=0.035)
    parser.add_argument("--score_residual_margin_width", type=float, default=0.020)
    parser.add_argument("--score_residual_min_gate", type=float, default=0.25)
    parser.add_argument("--score_residual_ce_weight", type=float, default=0.0)
    parser.add_argument(
        "--stagea_ce_aux_weight",
        type=float,
        default=0.0,
        help="Initial frozen Stage-A cosine-head CE auxiliary weight for Stage-B CLIP training.",
    )
    parser.add_argument("--stagea_ce_aux_final_weight", type=float, default=0.0)
    parser.add_argument("--stagea_ce_aux_decay_epochs", type=int, default=0)
    parser.add_argument("--stagea_ce_aux_start_epoch", type=int, default=0)
    parser.add_argument("--stagea_ce_aux_schedule", choices=["cosine", "linear", "constant"], default="cosine")
    parser.add_argument(
        "--stagea_ce_aux_target",
        choices=["pre_geo", "final"],
        default="pre_geo",
        help="Apply optional Stage-A CE auxiliary to pre-geo visual feature or final geo-conditioned feature.",
    )
    parser.add_argument("--stagea_ce_aux_label_smoothing", type=float, default=0.03)
    parser.add_argument("--stagea_ce_aux_species_weight", type=float, default=1.0)
    parser.add_argument("--stagea_ce_aux_genus_weight", type=float, default=0.25)
    parser.add_argument("--stagea_ce_aux_family_weight", type=float, default=0.15)
    parser.add_argument("--stagea_ce_aux_level0_weight", type=float, default=0.05)
    parser.add_argument("--score_logit_cache_root", type=str, default="outputs/experiments/forestclip/v26_semclip_score_cache")
    parser.add_argument("--use_score_logit_cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--semclip_ckpt_optical", type=str, default=DEFAULT_SCORE_OPTICAL_CKPT)
    parser.add_argument("--semclip_ckpt_msi", type=str, default=DEFAULT_SCORE_MSI_CKPT)
    parser.add_argument("--semclip_ckpt_sar", type=str, default=DEFAULT_SCORE_SAR_CKPT)
    parser.add_argument("--score_image_root", type=str, default=DEFAULT_SEMCLIP_IMAGE_ROOT)
    parser.add_argument("--score_label_root", type=str, default=DEFAULT_SEMCLIP_LABEL_ROOT)
    parser.add_argument("--score_input_size", type=int, default=224)
    parser.add_argument("--score_logit_batch_size", type=int, default=0)
    parser.add_argument("--score_prototype_batch_size", type=int, default=128)

    parser.add_argument("--oms_score_dump", help="Save OMS IDs, labels and online scores for cache verification.")
    args = parser.parse_args()
    return apply_config_defaults(args, load_yaml_config(args.config), parser)


def main():
    args = parse_run_args()

    # ── Setup ──
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.require_visual_warmup and not args.visual_warmup_ckpt:
        raise ValueError(
            "Stage B is configured as two-stage training and requires --visual_warmup_ckpt. "
            "Train Stage A first, then pass its best_model.pth here. Use "
            "--no-require_visual_warmup only for explicit scratch diagnostics."
        )
    if args.visual_warmup_ckpt and not args.allow_visual_warmup_init:
        raise ValueError(
            "Refusing to load --visual_warmup_ckpt because allow_visual_warmup_init=false. "
            "Formal V25/V26 final runs must not be initialized from CE-probe checkpoints; "
            "use --allow_visual_warmup_init only for an explicit bridge ablation."
        )
    validate_fusion_run_config(args)

    run_ts = datetime.now().strftime("%Y%m%d_%H%M")
    run_dir = Path(args.exp_dir) / args.run_name / f"{run_ts}_{args.run_name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.output_dir) / args.run_name / f"{run_ts}_{args.run_name}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print(f"Run dir: {run_dir}")
    print(f"Checkpoint dir: {ckpt_dir}")
    sync_fusion_dataset_label_root(args.label_root)

    # Save the configuration.
    config = vars(args).copy()
    for k, v in config.items():
        if isinstance(v, Path):
            config[k] = str(v)
    with open(run_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    # Load the dataset.
    print("\n[1/5] Loading data...")
    nc = {"level0": 4, "family": 23, "genus": 37, "species": 50}
    # Build image indexes.
    from forest_clip.data.forest_fusion_dataset import build_image_index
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
        disable_optical=args.disable_optical,
        disable_msi=args.disable_msi,
        disable_sar=args.disable_sar,
        training=True,
        train_augment=args.train_augment,
        aug_rotate90_p=args.aug_rotate90_p,
        aug_hflip_p=args.aug_hflip_p,
        aug_vflip_p=args.aug_vflip_p,
        aug_optical_jitter=args.aug_optical_jitter,
        mask_images_on_dropout=args.mask_images_on_dropout,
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
    )
    test_dataset = ForestFusionDataset(
        csv_path=args.test_csv,
        max_samples=args.max_test_samples,
        opt_ix=opt_ix,
        msi_ix=msi_ix,
        sar_ix=sar_ix,
        modality_dropout_p=0.0,
        ensure_at_least=3,
    )
    print(f"  Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, collate_fn=collate_fn, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_fn, pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_fn, pin_memory=True,
    )

    species_profiles = load_species_profiles(args.species_profile)
    print(f"  Species profiles loaded: {len(species_profiles)}")

    # ── Label mappings ──
    with open(args.train_csv, "r", newline="", encoding="utf-8-sig") as f:
        train_rows = enrich_rows(list(csv.DictReader(f)), species_profiles)

    mappings = build_label_mappings_from_rows(train_rows)
    hierarchy_maps = build_species_hierarchy_maps(train_rows, mappings, device)
    hierarchy_bundle = dict(hierarchy_maps)
    hierarchy_bundle["mappings"] = mappings
    print(f"  Species: {len(mappings['species'])}, Genus: {len(mappings['genus'])}, "
          f"Family: {len(mappings['family'])}, Level0: {len(mappings['level0'])}")

    # Build encoders.
    print(f"\n[2/5] Building O/M/S visual encoders (source={args.encoder_source})...")
    if args.encoder_source == "pretrained":
        encoders = build_pretrained_visual_encoders(device, num_classes=nc)
    elif args.encoder_source == "semclip_image":
        encoders = build_semclip_image_encoders(
            device,
            nc,
            {
                "optical": args.semclip_ckpt_optical,
                "msi": args.semclip_ckpt_msi,
                "sar": args.semclip_ckpt_sar,
            },
            force_encoder_geo=bool(args.encoder_use_geo),
        )
    else:
        encoders = build_purecls_encoders(
            device,
            num_classes=nc,
            purecls_ckpt_paths={
                "optical": args.optical_purecls_ckpt,
                "msi": args.msi_purecls_ckpt,
                "sar": args.sar_purecls_ckpt,
            },
            target_label_mappings=mappings,
        )
    encoder_train_report = configure_fusion_encoder_trainability(encoders, args.encoder_train_mode)
    print(f"  Encoder train mode: {args.encoder_train_mode} -> {encoder_train_report}")

    # Build the fusion model.
    model_cls = ForestCLIPOCMRFV26 if str(args.fusion_model_version).lower() in {"v26", "v27"} else ForestCLIPOCMRFV25
    print(f"\n[3/5] Building {args.fusion_model_version.upper()} OCMRF model...")
    model = model_cls(
        ggt_checkpoint_path=DEFAULT_GGT_CKPT,
        clip_model_name=DEFAULT_CLIP_MODEL,
        text_dim=512,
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
        prompt_style=args.prompt_style,
        text_context_mode=args.text_context_mode,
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
    )
    model.to(device)

    if args.visual_warmup_ckpt:
        report = load_visual_warmup_checkpoint(model, args.visual_warmup_ckpt, device)
        print(f"  Loaded Stage A visual warmup: {report}")
        encoder_report = load_stagea_encoder_checkpoint(encoders, args.visual_warmup_ckpt, device)
        if encoder_report:
            print(f"  Loaded Stage A encoder states: {encoder_report}")
        else:
            print("  Stage A checkpoint has no encoder_state_dicts; keeping current visual encoders.")

    class_counts = {level: len(mappings[level]) for level in MODEL_LEVELS}
    stagea_ce_aux_enabled = max(float(args.stagea_ce_aux_weight), float(args.stagea_ce_aux_final_weight)) > 0.0
    stagea_ce_aux_head = build_stagea_ce_aux_head(
        args.visual_warmup_ckpt if stagea_ce_aux_enabled else None,
        class_counts,
        args.common_dim,
        device,
        required=stagea_ce_aux_enabled,
    )
    if stagea_ce_aux_head is not None:
        print(
            "  Loaded frozen Stage-A CE auxiliary head "
            f"(init_weight={args.stagea_ce_aux_weight}, final={args.stagea_ce_aux_final_weight}, "
            f"schedule={args.stagea_ce_aux_schedule}, target={args.stagea_ce_aux_target})"
        )

    # Use the shared GGT text/context encoder in the main configuration; SemCLIP context is optional.
    context_load_report = load_context_encoder_and_logit_scale(
        model,
        args.context_ckpt,
        context_init_source=args.context_init_source,
        logit_scale_init=args.logit_scale_init,
        logit_scale_value=args.logit_scale_value,
    )

    # Freeze context encoder. Other trainability is controlled per epoch below.
    for p in model.context_encoder.parameters():
        p.requires_grad_(False)
    model.logit_scale.requires_grad_(True)  # Keep temperature trainable

    # ── Optimizer ──
    set_alignment_phase_trainability(
        model,
        freeze_fusion_core=(int(args.freeze_fusion_epochs) > 0 and not args.resume),
        semantic_adapter=bool(args.semantic_adapter_tuning),
        unfreeze_last_blocks=int(args.unfreeze_last_blocks),
    )
    breakdown = model.parameter_breakdown()
    print(f"  Encoder source policy: {ENCODER_SOURCE_POLICY}")
    print(f"  Model params: total={breakdown['total']['total']:,}, "
          f"trainable={breakdown['total']['trainable']:,}")

    param_groups = [
        {
            "params": [p for p in model.parameters() if p.requires_grad],
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "name": "fusion",
        }
    ]
    encoder_geo_lr = float(getattr(args, "encoder_geo_lr", 0.0))
    for mod, lr in (
        ("optical", args.optical_encoder_lr),
        ("msi", args.msi_encoder_lr),
        ("sar", args.sar_encoder_lr),
    ):
        geo_params: List[nn.Parameter] = []
        if encoder_geo_lr > 0:
            geo_module = getattr(encoders[mod], "geo_mlp", None)
            if geo_module is not None:
                geo_params = [p for p in geo_module.parameters() if p.requires_grad]
        geo_param_ids = {id(p) for p in geo_params}
        params = [
            p for p in encoders[mod].parameters()
            if p.requires_grad and id(p) not in geo_param_ids
        ]
        if params:
            param_groups.append({
                "params": params,
                "lr": lr,
                "weight_decay": args.encoder_weight_decay,
                "name": f"{mod}_encoder",
            })
        if geo_params:
            param_groups.append({
                "params": geo_params,
                "lr": encoder_geo_lr,
                "weight_decay": args.encoder_weight_decay,
                "name": f"{mod}_encoder_geo",
            })
    optimizer = AdamW(param_groups, lr=args.lr, weight_decay=args.weight_decay)
    total_steps = math.ceil(len(train_loader) / max(args.grad_accum, 1)) * args.epochs
    if args.lr_schedule == "cosine":
        warmup_steps = max(1, int(args.warmup_epochs) * math.ceil(len(train_loader) / max(args.grad_accum, 1)))

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return max((step + 1) / warmup_steps, 1e-3)
            progress = min((step - warmup_steps) / max(total_steps - warmup_steps, 1), 1.0)
            return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)
    else:
        scheduler = None

    scaler = GradScaler("cuda", enabled=args.fp16 and device.type == "cuda")

    # Resume
    start_epoch = 0
    best_val = -1.0
    best_val_top1 = 0.0
    best_val_top5 = 0.0
    best_val_missing_mean = 0.0
    best_metrics = None
    if args.resume:
        print(f"  Resuming from: {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = ckpt.get("epoch", 0)
        best_val = ckpt.get("best_val", -1.0)
        best_val_top1 = ckpt.get("best_val_top1", best_val if best_val > 0 else 0.0)
        best_val_top5 = ckpt.get("best_val_top5", 0.0)
        best_val_missing_mean = ckpt.get("best_val_missing_mean", 0.0)

    # Build text prototypes.
    print("\n[4/5] Building text prototypes...")
    text_prototypes = build_context_prototypes(
        model, train_rows, mappings, device, species_profiles, label_root=args.label_root,
    )
    for level in MODEL_LEVELS:
        print(f"  {level}: {text_prototypes[level].shape}")

    score_lookups: Dict[str, ScoreLogitLookup] = {}
    needs_score_lookup = bool(
        args.score_guidance_enabled
        or args.score_residual_enabled
        or args.score_distill_weight > 0
        or args.score_candidate_rerank_weight > 0
        or args.score_residual_ce_weight > 0
    )
    if needs_score_lookup:
        print("\n[4.5/5] Loading/collecting single-modal SemCLIP score guidance logits...")
        score_lookups = build_score_logit_lookups(args, species_profiles, device, expected_mappings=mappings)
        print(
            "  Score guidance cache ready: "
            + ", ".join(f"{split}={len(lookup.index)}" for split, lookup in score_lookups.items())
        )

    # Run the training loop.
    print("\n[5/5] Training...")
    if args.no_entropy_reg:
        args.entropy_weight = 0.0
        print("  Entropy regularization disabled")

    patience_counter = 0

    phase_frozen = None
    for epoch in range(start_epoch, args.epochs):
        print(f"\n--- Epoch {epoch + 1}/{args.epochs} ---")
        schedule = set_stageb_alignment_schedule(model, train_dataset, epoch, args)
        aux_factor = float(schedule["aux_factor"])
        missing_factor = float(schedule["missing_factor"])
        print(
            "  StageB schedule: "
            f"geo={schedule['geo_factor']:.2f} "
            f"aux={aux_factor:.2f} "
            f"missing={missing_factor:.2f} "
            f"skip={schedule['optical_output_skip']:.3f} "
            f"drop={schedule['modality_dropout_p']:.3f} "
            f"double_drop={schedule['double_drop_p']:.3f} "
            f"logit_scale={model.logit_scale.detach().exp().clamp(1.0, 100.0).item():.2f}"
        )
        stagea_ce_aux_weight = stagea_ce_aux_weight_for_epoch(args, epoch)
        if stagea_ce_aux_head is not None and stagea_ce_aux_weight > 0:
            print(f"  Stage-A CE auxiliary weight: {stagea_ce_aux_weight:.4f}")
        should_freeze = epoch < int(args.freeze_fusion_epochs)
        phase_key = (
            "semantic-adapter" if args.semantic_adapter_tuning else ("alignment-only" if should_freeze else "full-fusion"),
            should_freeze,
            int(args.unfreeze_last_blocks),
        )
        if phase_frozen != phase_key:
            stats = set_alignment_phase_trainability(
                model,
                freeze_fusion_core=should_freeze,
                semantic_adapter=bool(args.semantic_adapter_tuning),
                unfreeze_last_blocks=int(args.unfreeze_last_blocks),
            )
            phase_frozen = phase_key
            phase = "semantic-adapter" if args.semantic_adapter_tuning else ("alignment-only" if should_freeze else "full-fusion")
            print(
                f"  Trainability phase: {phase} "
                f"(trainable={stats['trainable']:,}/{stats['total']:,})"
            )
            refresh_optimizer_param_groups(optimizer, model, encoders, args)

        encoder_update_active = (
            args.encoder_train_mode != "frozen"
            and (epoch + 1) >= int(max(1, args.encoder_unfreeze_epoch))
        )
        if args.encoder_train_mode != "frozen" and not encoder_update_active:
            print(
                "  Encoder update delayed: "
                f"starts at epoch {int(max(1, args.encoder_unfreeze_epoch))}; "
                "current epoch trains fusion/alignment heads only."
            )

        train_losses = train_epoch(
            model, train_loader, encoders, optimizer, scaler,
            text_prototypes, device, hierarchy_bundle,
            clip_weight=args.clip_weight,
            rank_weight=args.rank_weight * aux_factor,
            anchor_weight=args.anchor_weight,
            entropy_weight=args.entropy_weight,
            taxonomy_proto_weight=args.taxonomy_proto_weight,
            taxonomy_proto_soft_alpha=args.taxonomy_proto_soft_alpha,
            prototype_ce_weight=args.prototype_ce_weight,
            hierarchy_soft_weight=args.hierarchy_soft_weight * aux_factor,
            topk_margin_weight=args.topk_margin_weight * aux_factor,
            topk_margin_k=args.topk_margin_k,
            topk_margin=args.topk_margin,
            subset_gain_weight=args.subset_gain_weight * aux_factor,
            subset_gain_margin=args.subset_gain_margin,
            subset_gain_temperature=args.subset_gain_temperature,
            subset_gain_subsets=args.subset_gain_subsets,
            missing_consistency_weight=args.missing_consistency_weight * missing_factor,
            missing_consistency_temperature=args.missing_consistency_temperature,
            score_lookup=score_lookups.get("train"),
            score_guidance_enabled=args.score_guidance_enabled and aux_factor > 0.0,
            score_guidance_strength_factor=aux_factor,
            score_prior_temperature=args.score_prior_temperature,
            score_teacher_mode=args.score_teacher_mode,
            score_teacher_fixed_weights=args.score_teacher_fixed_weights,
            score_teacher_prior_mix=args.score_teacher_prior_mix,
            score_distill_weight=args.score_distill_weight * aux_factor,
            score_distill_temperature=args.score_distill_temperature,
            score_candidate_rerank_weight=args.score_candidate_rerank_weight * aux_factor,
            score_candidate_teacher_topk=args.score_candidate_teacher_topk,
            score_candidate_student_topk=args.score_candidate_student_topk,
            score_candidate_temperature=args.score_candidate_temperature,
            score_candidate_mode=args.score_candidate_mode,
            score_candidate_margin=args.score_candidate_margin,
            group_query_aux_weight=args.group_query_aux_weight * aux_factor,
            group_query_aux_temperature_scale=args.group_query_aux_temperature_scale,
            score_residual_enabled=args.score_residual_enabled,
            score_residual_weight=args.score_residual_weight,
            score_residual_temperature=args.score_residual_temperature,
            score_residual_mode=args.score_residual_mode,
            score_residual_confidence_gate=args.score_residual_confidence_gate,
            score_residual_entropy_center=args.score_residual_entropy_center,
            score_residual_entropy_width=args.score_residual_entropy_width,
            score_residual_margin_center=args.score_residual_margin_center,
            score_residual_margin_width=args.score_residual_margin_width,
            score_residual_min_gate=args.score_residual_min_gate,
            score_residual_ce_weight=args.score_residual_ce_weight * aux_factor,
            stagea_ce_aux_head=stagea_ce_aux_head,
            stagea_ce_aux_weight=stagea_ce_aux_weight,
            stagea_ce_aux_target=args.stagea_ce_aux_target,
            stagea_ce_aux_label_smoothing=args.stagea_ce_aux_label_smoothing,
            stagea_ce_aux_species_weight=args.stagea_ce_aux_species_weight,
            stagea_ce_aux_genus_weight=args.stagea_ce_aux_genus_weight,
            stagea_ce_aux_family_weight=args.stagea_ce_aux_family_weight,
            stagea_ce_aux_level0_weight=args.stagea_ce_aux_level0_weight,
            encoder_use_geo=args.encoder_use_geo,
            train_encoders=encoder_update_active,
            grad_clip=args.grad_clip,
            grad_accum=args.grad_accum,
            scheduler=scheduler,
            log_interval=args.log_interval,
        )

        print(f"  Train loss: total={train_losses['total']:.4f} "
              f"clip={train_losses['clip']:.4f} rank={train_losses['rank']:.4f} "
              f"taxproto={train_losses['taxonomy_proto']:.4f} "
              f"proto={train_losses['prototype_ce']:.4f} "
              f"stagea_ce={train_losses['stagea_ce_aux']:.4f} "
              f"hsoft={train_losses['hierarchy_soft']:.4f} "
              f"topk={train_losses['topk_margin']:.4f} "
              f"gain={train_losses['subset_gain']:.4f} "
              f"miss={train_losses['missing_consistency']:.4f} "
              f"sg={train_losses['score_guidance']:.4f} "
              f"screrank={train_losses['score_candidate_rerank']:.4f} "
              f"gqaux={train_losses['group_query_aux']:.4f} "
              f"sgce={train_losses['score_residual_ce']:.4f} "
              f"entropy={train_losses['entropy']:.4f}")

        # Evaluate.
        if (epoch + 1) % args.eval_interval == 0 or epoch == args.epochs - 1:
            val_subsets = [s.strip() for s in str(args.val_eval_subsets).split(",") if s.strip()]
            if "OMS" not in val_subsets:
                val_subsets = ["OMS"] + val_subsets
            val_eval = evaluate_retrieval(
                model, val_loader, encoders, text_prototypes, device, mappings, hierarchy_maps, species_profiles,
                subsets=val_subsets,
                score_lookup=score_lookups.get("val"),
                score_args=args,
                score_guidance_active=args.score_guidance_enabled and aux_factor > 0.0,
                score_guidance_strength_factor=aux_factor,
                encoder_use_geo=args.encoder_use_geo,
                return_diagnostics=True,
                stagea_ce_head=stagea_ce_aux_head,
                semantic_logit_weight=args.semantic_logit_weight,
            )
            val_metrics = val_eval["metrics"]
            clean_val_metrics = val_eval["clean_metrics"]
            group_val_metrics = val_eval["group_query_metrics"]
            oms_val = val_metrics["OMS"]
            clean_oms_val = clean_val_metrics["OMS"]
            group_oms_val = group_val_metrics.get("OMS", {})
            val_sp = float(oms_val["species"]["top1"])
            val_sp5 = float(oms_val["species"]["top5"])
            clean_val_sp = float(clean_oms_val["species"]["top1"])
            clean_val_sp5 = float(clean_oms_val["species"]["top5"])
            missing_top1 = []
            if val_subsets != ["OMS"]:
                for subset in val_subsets:
                    if subset != "OMS" and subset in val_metrics:
                        missing_top1.append(float(val_metrics[subset]["species"]["top1"]))
            val_missing_mean = float(sum(missing_top1) / len(missing_top1)) if missing_top1 else 0.0
            print(f"  Val OMS: species top1={val_sp:.2f}% "
                  f"top5={val_sp5:.2f}% "
                  f"genus top1={oms_val['genus']['top1']:.2f}% "
                  f"family top1={oms_val['family']['top1']:.2f}% "
                  f"missing_mean={val_missing_mean:.2f}%")
            if bool(getattr(args, "score_residual_enabled", False)):
                print(
                    f"  Val OMS clean fusion: species top1={clean_val_sp:.2f}% "
                    f"top5={clean_val_sp5:.2f}% "
                    f"(residual delta={val_sp - clean_val_sp:+.2f}pp)"
                )
            if group_oms_val:
                group_parts = []
                for group_name in GROUP_QUERY_NAMES:
                    group_metric = group_oms_val.get(group_name, {})
                    if int(group_metric.get("total", 0)) > 0:
                        group_parts.append(
                            f"{group_name}=T1 {group_metric['top1']:.2f}/T5 {group_metric['top5']:.2f}"
                        )
                if group_parts:
                    print("  Val group-query species: " + " | ".join(group_parts))

            val_score = (
                val_sp
                + float(args.best_top5_weight) * val_sp5
                + float(args.best_missing_weight) * val_missing_mean
            )

            # Save best only after staged CLIP/geo/missing calibration is active.
            can_save_best = (epoch + 1) >= int(args.best_start_epoch)
            if val_score > best_val and can_save_best:
                best_val = val_score
                best_val_top1 = val_sp
                best_val_top5 = val_sp5
                best_val_missing_mean = val_missing_mean
                best_metrics = val_metrics
                patience_counter = 0
                best_path = ckpt_dir / "best_model.pth"
                torch.save({
                    "stage": fusion_stage_name(args),
                    "model": fusion_display_name(args),
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "encoder_state_dicts": {
                        mod: enc.state_dict()
                        for mod, enc in encoders.items()
                    },
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                    "scaler_state_dict": scaler.state_dict(),
                    "best_val": best_val,
                    "best_val_score": best_val,
                    "best_val_top1": best_val_top1,
                    "best_val_top5": best_val_top5,
                    "best_val_missing_mean": best_val_missing_mean,
                    "best_score_policy": f"top1_plus_{args.best_top5_weight}_top5_plus_{args.best_missing_weight}_missing_mean",
                    "val_metrics": val_metrics,
                    "clean_val_metrics": clean_val_metrics,
                    "group_query_val_metrics": group_val_metrics,
                    "encoder_source_policy": ENCODER_SOURCE_POLICY,
                    "context_load_report": context_load_report,
                    "stageb_schedule": schedule,
                    "stagea_ce_aux_weight_epoch": stagea_ce_aux_weight,
                    "stagea_ce_aux_head_loaded": stagea_ce_aux_head is not None,
                    "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                }, best_path)
                print(
                    f"  ✅ New best: saved to {best_path} "
                    f"(score={best_val:.2f}, top1={best_val_top1:.2f}, "
                    f"top5={best_val_top5:.2f}, missing_mean={best_val_missing_mean:.2f})"
                )
            else:
                if not can_save_best:
                    print(
                        f"  Warmup validation only: best saving starts at epoch "
                        f"{int(args.best_start_epoch)}"
                    )
                else:
                    patience_counter += 1
                if patience_counter >= args.early_stopping_patience:
                    print(f"  Early stopping at epoch {epoch + 1}")
                    break

    # Run final testing.
    print("\n=== Final Test ===")
    setattr(model, "geo_fusion_weight", 1.0)
    if best_metrics:
        # Load best model
        best_path = ckpt_dir / "best_model.pth"
        ckpt = torch.load(best_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        if isinstance(ckpt.get("encoder_state_dicts"), Mapping):
            for mod, state in ckpt["encoder_state_dicts"].items():
                if mod in encoders and isinstance(state, Mapping):
                    encoders[mod].load_state_dict(state, strict=False)
    elif not (ckpt_dir / "best_model.pth").exists():
        fallback_path = ckpt_dir / "last_model.pth"
        torch.save({
            "epoch": args.epochs,
            "model_state_dict": model.state_dict(),
            "encoder_state_dicts": {
                mod: enc.state_dict()
                for mod, enc in encoders.items()
            },
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state_dict": scaler.state_dict(),
            "best_val": best_val,
            "val_metrics": best_metrics,
            "encoder_source_policy": ENCODER_SOURCE_POLICY,
            "context_load_report": context_load_report,
            "stagea_ce_aux_head_loaded": stagea_ce_aux_head is not None,
            "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "note": "No validation checkpoint was saved; this is the final model state.",
        }, fallback_path)
        print(f"  [WARN] No best checkpoint saved; final state saved to {fallback_path}")

    final_subsets = [s.strip() for s in str(args.final_eval_subsets).split(",") if s.strip()]
    if not final_subsets:
        final_subsets = list(SUBSETS.keys())
    test_eval = evaluate_retrieval(
        model, test_loader, encoders, text_prototypes, device, mappings, hierarchy_maps, species_profiles,
        subsets=final_subsets,
        oms_score_dump=args.oms_score_dump,
        score_lookup=score_lookups.get("test"),
        score_args=args,
        score_guidance_active=args.score_guidance_enabled,
        score_guidance_strength_factor=1.0,
        encoder_use_geo=args.encoder_use_geo,
        return_diagnostics=True,
        stagea_ce_head=stagea_ce_aux_head,
        semantic_logit_weight=args.semantic_logit_weight,
    )
    test_metrics = test_eval["metrics"]
    clean_test_metrics = test_eval["clean_metrics"]
    group_query_test_metrics = test_eval["group_query_metrics"]
    for subset, subset_metrics in test_metrics.items():
        print(f"  [{subset}]")
        for level in MODEL_LEVELS:
            metric = subset_metrics.get(level, {})
            print(f"    Test {level:10s}: top1={float(metric.get('top1', 0.0)):6.2f}% "
                  f"top5={float(metric.get('top5', 0.0)):6.2f}% (n={int(metric.get('total', 0))})")
        clean_subset = clean_test_metrics.get(subset, {}) if isinstance(clean_test_metrics, Mapping) else {}
        if bool(getattr(args, "score_residual_enabled", False)) and clean_subset:
            clean_species = clean_subset.get("species", {})
            print(
                "    Test clean species: "
                f"top1={float(clean_species.get('top1', 0.0)):6.2f}% "
                f"top5={float(clean_species.get('top5', 0.0)):6.2f}% "
                f"(delta={subset_metrics['species']['top1'] - float(clean_species.get('top1', 0.0)):+.2f}pp)"
            )
        group_subset = group_query_test_metrics.get(subset, {}) if isinstance(group_query_test_metrics, Mapping) else {}
        group_parts = []
        for group_name in GROUP_QUERY_NAMES:
            group_metric = group_subset.get(group_name, {})
            if int(group_metric.get("total", 0)) > 0:
                group_parts.append(
                    f"{group_name}=T1 {group_metric['top1']:.2f}/T5 {group_metric['top5']:.2f}"
                )
        if group_parts:
            print("    Test group-query species: " + " | ".join(group_parts))

    # Save results
    results = {
        "run_name": args.run_name,
        "timestamp": run_ts,
        "model": fusion_display_name(args),
        "stage": fusion_stage_name(args),
        "fusion_version": fusion_version_tag(args),
        "encoder_source_policy": ENCODER_SOURCE_POLICY,
        "metric_policy": "species prototype retrieval with genus/family/level0 derived from species predictions",
        "test_metrics": test_metrics,
        "clean_test_metrics": clean_test_metrics,
        "group_query_test_metrics": group_query_test_metrics,
        "best_val": best_val,
        "best_val_score": best_val,
        "best_val_top1": best_val_top1,
        "best_val_top5": best_val_top5,
        "best_val_missing_mean": best_val_missing_mean,
        "best_score_policy": f"top1_plus_{args.best_top5_weight}_top5_plus_{args.best_missing_weight}_missing_mean",
        "context_load_report": context_load_report,
        "stagea_ce_aux_head_loaded": stagea_ce_aux_head is not None,
        "parameter_breakdown": breakdown,
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    with open(run_dir / "metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    write_summary(
        run_dir / "summary.md",
        args,
        best_val,
        test_metrics,
        breakdown,
        ckpt_dir,
    )
    print(f"\nResults saved to {run_dir / 'metrics.json'}")
    print(f"Summary saved to {run_dir / 'summary.md'}")

    if args.semantic_feature_export_dir:
        export_dir = Path(args.semantic_feature_export_dir)
        export_dir.mkdir(parents=True, exist_ok=True)
        source_checkpoint = str(ckpt_dir / "best_model.pth")
        text_space_id = (
            f"frozen_GGT_6M:{args.text_context_mode}:"
            f"taxonomy={getattr(args, 'taxonomy_weight', 0.72)}:"
            f"description={getattr(args, 'description_weight', 0.28)}"
        )
        for split, loader, csv_path in (
            ("train", train_loader, args.train_csv),
            ("val", val_loader, args.val_csv),
            ("test", test_loader, args.test_csv),
        ):
            export_no_geo_semantic_features(
                model, loader, encoders, text_prototypes["species"], device,
                str(export_dir / f"{split}_semantic.pt"),
                split_csv=csv_path,
                source_checkpoint=source_checkpoint,
                visual_source=fusion_display_name(args),
                text_space_id=text_space_id,
                mappings=mappings,
            )
        print(f"Semantic feature exports saved to {export_dir}")

if __name__ == "__main__":
    main()
