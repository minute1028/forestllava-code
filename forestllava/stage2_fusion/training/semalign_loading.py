"""Formal single-modal SemCLIP construction helpers for fusion experiments.

The fusion code should not approximate the official O/MSI/SAR SemCLIP branches
when it needs paper-facing native logits or frozen encoder features.  This file
centralizes the same checkpoint-config driven construction used by
``forestllava.stage3_semalign_geo.semalign.train_single_modal`` and the
direct weighted-logit evaluator.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from forestllava.stage3_semalign_geo.semalign.msi import (
    ForestMSIDualPathSemCLIP,
    ForestMSISharpBroadSemCLIP,
    ForestMSISemCLIP,
)
from forestllava.stage3_semalign_geo.semalign.optical import ForestOpticalSemCLIP
from forestllava.stage3_semalign_geo.semalign.sar import ForestSARSemCLIP
from forestllava.stage3_semalign_geo.semalign.train_single_modal import (
    DEFAULT_IMAGE_ROOT,
    DEFAULT_LABEL_ROOT,
    SingleModalSemCLIPDataset,
    apply_rank_profile,
    build_context_prototypes,
    build_parser,
    build_image_encoder,
    build_image_index,
)


MODALITIES = ("optical", "msi", "sar")


def load_semclip_checkpoint(ckpt_path: str) -> Mapping[str, object]:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if not isinstance(ckpt, Mapping):
        raise ValueError(f"Checkpoint must be a mapping: {ckpt_path}")
    return ckpt


def checkpoint_config_args(
    modality: str,
    ckpt: Mapping[str, object],
) -> argparse.Namespace:
    """Return a checkpoint config namespace with official parser defaults filled.

    The formal native path must match
    ``forestllava.stage3_semalign_geo.semalign.train_single_modal`` exactly.
    Hand-maintained fallback defaults easily drift from that parser and can shift
    O/M/S-only retrieval.  Use the official parser as the single source of
    defaults, then overlay the checkpoint config saved by the original run.
    """
    config = dict(ckpt.get("config", {}))
    if not config:
        raise ValueError("SemCLIP checkpoint missing config; cannot reproduce official path")
    defaults = vars(build_parser().parse_args(["--modality", modality]))
    defaults.update(config)
    args = argparse.Namespace(**defaults)
    args = apply_rank_profile(args)
    if getattr(args, "modality", modality) != modality:
        raise ValueError(
            f"Checkpoint modality mismatch: expected {modality}, got {getattr(args, 'modality', None)}"
        )
    # Compatibility for very old checkpoints written before the final parser
    # names were fixed. Current official checkpoints already use parser names.
    if getattr(args, "msi_semclip_variant", "") == "standard":
        args.msi_semclip_variant = "legacy"
    return args


def _semclip_class(modality: str, args: argparse.Namespace):
    if modality == "optical":
        return ForestOpticalSemCLIP
    if modality == "sar":
        return ForestSARSemCLIP
    if args.msi_semclip_variant == "dual_path_late_fusion":
        args.use_msi_branch_alignment = True
        args.msi_branch_delta_scale_init = 0.0
        args.msi_branch_delta_scale_max = 0.0
        return ForestMSIDualPathSemCLIP
    if args.msi_semclip_variant == "sharp_broad":
        args.use_msi_branch_alignment = True
        args.msi_semantic_fusion_mode = "spectral_feature_anchor_decur_residual"
        return ForestMSISharpBroadSemCLIP
    return ForestMSISemCLIP


def _init_forced_encoder_geo_adapter(image_encoder: torch.nn.Module) -> None:
    """Initialize newly forced encoder-geo adapters with a tiny active path."""
    geo_mlp = getattr(image_encoder, "geo_mlp", None)
    if geo_mlp is None:
        return
    head = getattr(geo_mlp, "head", None)
    if isinstance(head, nn.Linear):
        nn.init.normal_(head.weight, std=1e-4)
        nn.init.zeros_(head.bias)
    scale = getattr(geo_mlp, "scale", None)
    if isinstance(scale, nn.Parameter):
        with torch.no_grad():
            scale.fill_(0.03)


def build_semclip_model_from_checkpoint(
    modality: str,
    ckpt: Mapping[str, object],
    num_classes: Mapping[str, int],
    device: torch.device,
    *,
    force_encoder_geo: bool = False,
) -> Tuple[torch.nn.Module, argparse.Namespace]:
    """Build and strict-load the full official single-modal SemCLIP model."""
    args = checkpoint_config_args(modality, ckpt)
    if force_encoder_geo:
        args.use_encoder_geo = True
    image_encoder, image_dim = build_image_encoder(args, num_classes)
    semclip_cls = _semclip_class(modality, args)

    model_kwargs = dict(
        image_encoder=image_encoder,
        image_feature_dim=image_dim,
        ggt_checkpoint_path=args.ggt_checkpoint,
        clip_model_name=args.clip_model,
        embed_dim=args.embed_dim,
        local_files_only=args.local_files_only,
        tune_text=args.tune_text,
        tune_geo=args.tune_geo,
        dropout=args.dropout,
        prompt_style=args.prompt_style,
        text_context_mode=args.text_context_mode,
        taxonomy_weight=args.taxonomy_weight,
        description_weight=args.description_weight,
        geo_scale_init=args.geo_scale_init,
        geo_scale_max=args.geo_scale_max,
        use_context_geo=args.use_context_geo,
        context_geo_fusion_mode=args.context_geo_fusion_mode,
        use_image_geo_fusion=not args.no_image_geo_fusion,
        image_geo_fusion_mode=args.image_geo_fusion_mode,
        freeze_image_geo_auxiliary=not args.unfreeze_image_geo_auxiliary,
        image_projector_type=args.image_projector_type,
        use_msi_branch_alignment=(modality == "msi" and args.use_msi_branch_alignment),
        msi_branch_gate_mode=args.msi_branch_gate_mode,
        msi_branch_feature_dim=args.embed_dim,
        msi_branch_delta_scale_init=args.msi_branch_delta_scale_init,
        msi_branch_delta_scale_max=args.msi_branch_delta_scale_max,
        msi_branch_reliability_temperature=args.msi_branch_reliability_temperature,
        msi_branch_min_main_weight=args.msi_branch_min_main_weight,
        msi_branch_min_spectral_weight=args.msi_branch_min_spectral_weight,
        msi_branch_max_decur_weight=args.msi_branch_max_decur_weight,
        msi_semantic_fusion_mode=args.msi_semantic_fusion_mode,
        msi_semantic_decur_residual_init=args.msi_semantic_decur_residual_init,
        msi_semantic_decur_residual_max=args.msi_semantic_decur_residual_max,
        msi_semantic_spectral_residual_init=args.msi_semantic_spectral_residual_init,
        msi_semantic_spectral_residual_max=args.msi_semantic_spectral_residual_max,
        use_msi_semantic_late_interaction=(modality == "msi" and args.use_msi_semantic_late_interaction),
        msi_late_interaction_weight=args.msi_late_interaction_weight,
        msi_late_interaction_loss_weight=args.msi_late_interaction_loss_weight,
        msi_multi_view_retrieval_weight=args.msi_multi_view_retrieval_weight,
        msi_multi_view_loss_weight=args.msi_multi_view_loss_weight,
        msi_multi_view_spectral_weight=args.msi_multi_view_spectral_weight,
        msi_multi_view_decur_weight=args.msi_multi_view_decur_weight,
        num_level0=num_classes["level0"],
        num_family=num_classes["family"],
        num_genus=num_classes["genus"],
        num_species=num_classes["species"],
    )
    if semclip_cls is ForestMSIDualPathSemCLIP:
        model_kwargs.update(
            msi_logit_fusion_mode=args.msi_logit_fusion_mode,
            msi_decur_logit_weight=args.msi_decur_logit_weight,
            msi_spectral_logit_weight=args.msi_spectral_logit_weight,
            msi_main_logit_weight=args.msi_main_logit_weight,
            msi_dual_anchor=args.msi_dual_anchor,
            msi_confidence_gate_scale=args.msi_confidence_gate_scale,
            msi_confidence_gate_bias=args.msi_confidence_gate_bias,
            msi_top1_preserve_bias=args.msi_top1_preserve_bias,
        )
    if semclip_cls is ForestMSISharpBroadSemCLIP:
        model_kwargs.update(
            msi_broad_decur_weight=args.msi_broad_decur_weight,
            msi_broad_spectral_weight=args.msi_broad_spectral_weight,
            msi_broad_late_weight=args.msi_broad_late_weight,
            msi_broad_residual_scale_init=args.msi_broad_residual_scale_init,
            msi_broad_residual_scale_max=args.msi_broad_residual_scale_max,
            msi_broad_top1_bias=args.msi_broad_top1_bias,
            msi_broad_gate_temperature=args.msi_broad_gate_temperature,
        )

    model = semclip_cls(**model_kwargs)
    model.disable_image_geo_fusion = bool(args.no_image_geo_fusion)
    state_dict = ckpt["model_state_dict"]
    needs_forced_geo_adapter = bool(
        force_encoder_geo and not bool(ckpt.get("config", {}).get("use_encoder_geo", False))
    )
    sar_mid_token_missing = bool(
        modality == "sar"
        and hasattr(model.image_encoder, "effnet_mid_token_proj")
        and not any("image_encoder.effnet_mid_token_proj." in key for key in state_dict)
    )
    strict = not bool(needs_forced_geo_adapter or sar_mid_token_missing)
    msg = model.load_state_dict(state_dict, strict=strict)
    if not strict:
        allowed_missing_prefixes = (
            "image_encoder.geo_mlp.",
            # Current SAR V7 exposes mid-level EfficientNet tokens for multi-scale
            # fusion. Older formal SemCLIP checkpoints do not contain this
            # projection, so initialize it from the module defaults when forcing
            # encoder-side geo/aligned feature extraction.
            "image_encoder.effnet_mid_token_proj.",
        )
        missing = [
            key for key in msg.missing_keys
            if not key.startswith(allowed_missing_prefixes)
        ]
        unexpected = list(msg.unexpected_keys)
        if missing or unexpected:
            raise RuntimeError(
                "SemCLIP checkpoint compatible non-strict load had disallowed "
                f"mismatches: missing={missing[:12]}, unexpected={unexpected[:12]}"
            )
        if needs_forced_geo_adapter:
            _init_forced_encoder_geo_adapter(model.image_encoder)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, args


def build_image_encoder_from_checkpoint(
    modality: str,
    ckpt_path: str,
    num_classes: Mapping[str, int],
    device: torch.device,
    *,
    force_encoder_geo: bool = False,
) -> Tuple[torch.nn.Module, argparse.Namespace]:
    """Build the official image encoder by strict-loading its parent SemCLIP."""
    ckpt = load_semclip_checkpoint(ckpt_path)
    model, args = build_semclip_model_from_checkpoint(
        modality,
        ckpt,
        num_classes,
        device,
        force_encoder_geo=force_encoder_geo,
    )
    image_encoder = model.image_encoder
    image_encoder.to(device).eval()
    for p in image_encoder.parameters():
        p.requires_grad_(False)
    # Drop references to text/projector modules while keeping the encoder object.
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return image_encoder, args


class FormalSemCLIPLogitScorer:
    """Compute formal O/MSI/SAR SemCLIP species logits for fusion batches.

    This deliberately uses full single-modal SemCLIP models and each model's own
    ``retrieval_logits()`` implementation.  It is heavier than the old fusion
    wrapper approximation, but it exactly matches the paper-facing
    WeightedLogit-DirectSemCLIP baseline.
    """

    def __init__(
        self,
        ckpt_paths: Mapping[str, str],
        num_classes: Mapping[str, int],
        train_csv: str,
        text_queries: List[Dict[str, str]],
        mappings: Mapping[str, Mapping[str, int]],
        device: torch.device,
        species_profiles: Optional[Mapping[str, object]] = None,
        prototype_batch_size: int = 128,
    ) -> None:
        self.device = device
        self.models: Dict[str, torch.nn.Module] = {}
        self.args: Dict[str, argparse.Namespace] = {}
        self.species_prototypes: Dict[str, torch.Tensor] = {}
        missing = [mod for mod in MODALITIES if not ckpt_paths.get(mod)]
        if missing:
            raise ValueError(f"FormalSemCLIPLogitScorer missing checkpoints: {missing}")

        optical_ckpt = load_semclip_checkpoint(ckpt_paths["optical"])
        optical_config = dict(optical_ckpt.get("config", {}))
        image_root = optical_config.get("image_root", DEFAULT_IMAGE_ROOT)
        label_root = optical_config.get("label_root", DEFAULT_LABEL_ROOT)
        input_size = int(optical_config.get("input_size", 224))
        image_dir = str(Path(image_root) / SingleModalSemCLIPDataset.MODALITY_DIRS["optical"])
        train_ds = SingleModalSemCLIPDataset(
            modality="optical",
            csv_path=train_csv,
            image_root=image_root,
            label_root=label_root,
            max_samples=None,
            input_size=input_size,
            training=False,
            image_index=build_image_index(image_dir),
            species_profiles=species_profiles,
        )

        for mod in MODALITIES:
            ckpt = optical_ckpt if mod == "optical" else load_semclip_checkpoint(ckpt_paths[mod])
            model, model_args = build_semclip_model_from_checkpoint(
                mod, ckpt, num_classes, device,
            )
            prototypes = build_context_prototypes(
                model,
                text_queries,
                train_ds,
                mappings,
                device,
                batch_size=prototype_batch_size,
            )
            self.models[mod] = model
            self.args[mod] = model_args
            self.species_prototypes[mod] = F.normalize(
                prototypes["species"].detach().float(), dim=-1,
            ).to(device)

    def eval(self) -> "FormalSemCLIPLogitScorer":
        for model in self.models.values():
            model.eval()
        return self

    @torch.no_grad()
    def logits_from_fusion_batch(
        self,
        batch: Mapping[str, object],
    ) -> Dict[str, torch.Tensor]:
        """Return formal native species logits for a ``ForestFusionDataset`` batch."""
        aux = batch["geo"].to(device=self.device, dtype=torch.float32)
        aux_mask = batch["geo_mask"].to(device=self.device, dtype=torch.bool)
        logits: Dict[str, torch.Tensor] = {}
        for mod in MODALITIES:
            images = batch[mod].to(device=self.device, dtype=torch.float32)
            model = self.models[mod]
            args = self.args[mod]
            image_z, encoder_out = model.encode_image_with_output(
                images,
                geo=aux if not getattr(model, "disable_image_geo_fusion", False) else None,
                geo_mask=aux_mask,
                encoder_geo=aux if getattr(args, "use_encoder_geo", False) else None,
                encoder_geo_mask=aux_mask if getattr(args, "use_encoder_geo", False) else None,
                species_prototypes=(
                    self.species_prototypes[mod]
                    if getattr(args, "msi_branch_gate_mode", "") == "prototype_confidence"
                    else None
                ),
            )
            logits[mod] = model.retrieval_logits(
                image_z.float(), encoder_out, self.species_prototypes[mod],
            ).detach()
        return logits
