"""Train VisualFusion-v9D discriminative-carrier feature fusion."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from forest_clip.model.hierarchy_heads import HierarchyHeads
from forest_clip.model.text.class_prototype_bank import MODEL_LEVELS
from forest_clip.model.visual_fusion.visual_fusion_v9d import VisualFusionV9D
from forest_clip.train.fusion.train_visual_ocmrf_warmup_v25 import (
    build_parser as _core_build_parser,
    main as _core_main,
)
import forest_clip.train.fusion.train_visual_ocmrf_warmup_v25 as warmup_core


_RUNTIME_ARGS: argparse.Namespace | None = None


def _target_mappings(csv_path: str) -> Dict[str, Dict[str, int]]:
    columns = {
        "level0": "level0",
        "family": "level1_family",
        "genus": "level2_genus",
        "species": "level3_species",
    }
    mappings = {level: {} for level in MODEL_LEVELS}
    with open(csv_path, newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            for level, column in columns.items():
                name = str(row.get(column, "")).strip()
                if name and name not in mappings[level]:
                    mappings[level][name] = len(mappings[level])
    return mappings


def _aligned_classifier_geometry(
    checkpoint_path: str,
    source_mappings: Mapping[str, Mapping[str, int]],
    target_mappings: Mapping[str, Mapping[str, int]],
) -> torch.Tensor:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model_state_dict", checkpoint)
    rows = []
    for level in MODEL_LEVELS:
        target_order = sorted(target_mappings[level], key=target_mappings[level].get)
        source = source_mappings.get(level)
        if not isinstance(source, Mapping):
            raise RuntimeError(f"Official class mapping is missing level={level}")
        index = torch.tensor([int(source[name]) for name in target_order], dtype=torch.long)
        key = f"hierarchy_heads.heads.{level}.1.weight"
        rows.append(state[key].float().index_select(0, index))
    geometry = torch.cat(rows, dim=0)
    return geometry / geometry.norm(dim=1, keepdim=True).clamp_min(1e-6)


class VisualFusionV9DCarrierHead(nn.Module):
    """Frozen official optical boundary plus feature-conditioned residual heads."""

    uses_model_output = True

    def __init__(self, class_counts: Mapping[str, int], dim: int = 768, **_: object) -> None:
        super().__init__()
        if _RUNTIME_ARGS is None:
            raise RuntimeError("V9D runtime arguments were not initialized before constructing the head.")
        self.base = HierarchyHeads(
            feature_dim=dim,
            num_level0=int(class_counts["level0"]),
            num_family=int(class_counts["family"]),
            num_genus=int(class_counts["genus"]),
            num_species=int(class_counts["species"]),
        )
        self.fused_delta = nn.ModuleDict({
            level: nn.Linear(dim, int(class_counts[level]), bias=True) for level in MODEL_LEVELS
        })
        self.missing_delta = (
            nn.ModuleDict({
                subset: nn.ModuleDict({
                    level: nn.Linear(dim, int(class_counts[level]), bias=True) for level in MODEL_LEVELS
                })
                for subset in ("OM", "OS", "MS")
            })
            if bool(getattr(_RUNTIME_ARGS, "enable_missing_residual_head", False))
            else None
        )
        self.pair_correction_max = float(getattr(_RUNTIME_ARGS, "pair_correction_max", 0.35))
        self.pair_uncertainty_floor = float(getattr(_RUNTIME_ARGS, "pair_uncertainty_floor", 0.15))
        self.use_source_task_logits = bool(getattr(_RUNTIME_ARGS, "transfer_classifier_geometry", True))
        if self.use_source_task_logits:
            self._load_official_optical_head(
                _RUNTIME_ARGS.optical_purecls_ckpt,
                _RUNTIME_ARGS.msi_purecls_ckpt,
                _RUNTIME_ARGS.train_csv,
            )
        else:
            # Expanded label spaces keep transferred visual encoders but learn
            # all hierarchy decision rows from the target training split.
            print("  [V9D head] target hierarchy heads initialized for the expanded label space")
        for layer in self.fused_delta.values():
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        if self.missing_delta is not None:
            for subset_head in self.missing_delta.values():
                for layer in subset_head.values():
                    nn.init.zeros_(layer.weight)
                    nn.init.zeros_(layer.bias)
        if bool(getattr(_RUNTIME_ARGS, "freeze_full_v9_for_missing", False)):
            for layer in self.fused_delta.values():
                layer.requires_grad_(False)

    @torch.no_grad()
    def initialize_missing_head_from_full(self) -> None:
        # Formal missing-aware training starts directly from unimodal encoders;
        # pair heads intentionally remain zero-initialized around their strongest
        # unimodal decision boundary.
        return

    def _load_official_optical_head(self, optical_path: str, mapping_path: str, train_csv: str) -> None:
        optical_ckpt = torch.load(optical_path, map_location="cpu", weights_only=False)
        mapping_ckpt = torch.load(mapping_path, map_location="cpu", weights_only=False)
        state = optical_ckpt.get("model_state_dict", optical_ckpt)
        source = mapping_ckpt.get("label_mappings", {})
        target = _target_mappings(train_csv)
        loaded: Dict[str, torch.Tensor] = {}
        for level in MODEL_LEVELS:
            source_map = source.get(level)
            if not isinstance(source_map, Mapping):
                raise RuntimeError(f"Official class mapping is missing level={level}")
            target_order = sorted(target[level], key=target[level].get)
            index = torch.tensor([int(source_map[name]) for name in target_order], dtype=torch.long)
            prefix = f"hierarchy_heads.heads.{level}"
            loaded[f"heads.{level}.0.weight"] = state[f"{prefix}.0.weight"]
            loaded[f"heads.{level}.0.bias"] = state[f"{prefix}.0.bias"]
            loaded[f"heads.{level}.1.weight"] = state[f"{prefix}.1.weight"].index_select(0, index)
            loaded[f"heads.{level}.1.bias"] = state[f"{prefix}.1.bias"].index_select(0, index)
        self.base.load_state_dict(loaded, strict=True)
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)

    def _logits_from_feature(self, feature: torch.Tensor) -> Dict[str, torch.Tensor]:
        # Used only by auxiliary diagnostics; the full forward path is mask aware.
        base = self.base(feature)
        return {level: base[level] + self.fused_delta[level](feature) for level in MODEL_LEVELS}

    def _bounded_pair_correction(
        self,
        anchor_logits: torch.Tensor,
        correction: torch.Tensor,
    ) -> torch.Tensor:
        """Allow weak-modality corrections mainly when the anchor is uncertain."""
        classes = max(int(anchor_logits.size(-1)), 2)
        probs = F.softmax(anchor_logits.detach().float(), dim=-1)
        entropy = -(probs * probs.clamp_min(1e-8).log()).sum(dim=-1) / anchor_logits.new_tensor(classes).log()
        floor = min(max(self.pair_uncertainty_floor, 0.0), 1.0)
        gate = floor + (1.0 - floor) * entropy.to(anchor_logits.dtype)
        return gate[:, None] * self.pair_correction_max * torch.tanh(correction)

    def forward(self, output: torch.Tensor | Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        if not isinstance(output, Mapping):
            return self._logits_from_feature(output)
        feature = output.get("classification_feature", output["image_feature"])
        mask = output.get("modality_mask")
        if not isinstance(mask, torch.Tensor):
            mask = feature.new_ones(feature.size(0), 3)
        available = mask.gt(0.5)
        base = self.base(feature)
        full_oms = available.all(dim=1)
        source_logits = output.get("unimodal_logits")
        source_logits = source_logits if isinstance(source_logits, Mapping) else {}
        subset_masks = {
            "O": available[:, 0] & ~available[:, 1] & ~available[:, 2],
            "M": ~available[:, 0] & available[:, 1] & ~available[:, 2],
            "S": ~available[:, 0] & ~available[:, 1] & available[:, 2],
            "OM": available[:, 0] & available[:, 1] & ~available[:, 2],
            "OS": available[:, 0] & ~available[:, 1] & available[:, 2],
            "MS": ~available[:, 0] & available[:, 1] & available[:, 2],
        }
        pair_anchor = {"OM": "O", "OS": "O", "MS": "M"}
        result = {}
        for level in MODEL_LEVELS:
            fused_logits = base[level] + self.fused_delta[level](feature)
            logits = torch.where(full_oms[:, None], fused_logits, base[level])
            if self.missing_delta is not None:
                # This identity preservation is part of the formal missing-aware
                # mechanism. The strict OMS-only control intentionally lacks it.
                if self.use_source_task_logits:
                    for subset in ("M", "S"):
                        branch = source_logits.get(subset)
                        if isinstance(branch, Mapping) and isinstance(branch.get(level), torch.Tensor):
                            logits = torch.where(subset_masks[subset][:, None], branch[level], logits)
                for subset, anchor in pair_anchor.items():
                    branch = source_logits.get(anchor)
                    if self.use_source_task_logits:
                        if not isinstance(branch, Mapping) or not isinstance(branch.get(level), torch.Tensor):
                            continue
                        anchor_logits = branch[level]
                    else:
                        anchor_logits = base[level]
                    correction = self.missing_delta[subset][level](feature)
                    if subset in {"OM", "OS"}:
                        correction = self._bounded_pair_correction(anchor_logits, correction)
                    pair_logits = anchor_logits + correction
                    logits = torch.where(subset_masks[subset][:, None], pair_logits, logits)
            result[level] = logits
        return result

    def parameter_breakdown(self) -> Dict[str, Dict[str, float]]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"v9d_carrier_head": {"total": total, "trainable": trainable, "trainable_ratio": 100.0 * trainable / max(total, 1)}}


def fusion_version_tag(args: argparse.Namespace) -> str:
    return "visual_fusion_v9d_dcc"


def fusion_display_name(args: argparse.Namespace) -> str:
    return "VisualFusion-v9D-DCC"


def fusion_stage_name(args: argparse.Namespace) -> str:
    return "visual_fusion_v9d_discriminative_carrier_cls"


def build_visual_model(args: argparse.Namespace, device: torch.device) -> VisualFusionV9D:
    global _RUNTIME_ARGS
    _RUNTIME_ARGS = args
    if int(getattr(args, "optical_resize_to", 0) or 0) != 224:
        raise ValueError(
            "V9D requires optical_resize_to=224 to match the official DINOv3-NIR training pipeline."
        )
    model = VisualFusionV9D(
        output_dim=768,
        fusion_dim=768,
        dropout=args.dropout,
        token_budget_optical=args.token_budget_optical,
        token_budget_msi=args.token_budget_msi,
        token_budget_sar=args.token_budget_sar,
        groups=args.groups,
        equal_nonnull=getattr(args, "equal_nonnull", False),
        random_group_seed=getattr(args, "random_group_seed", None),
        bottleneck=args.bottleneck,
        fine_bottleneck=args.fine_bottleneck,
        weak_fine_init=args.weak_fine_init,
        residual_budget_init=args.residual_budget_init,
        residual_budget_max=args.residual_budget_max,
        uncertain_budget_boost=args.uncertain_budget_boost,
        evidence_temperature=args.evidence_temperature,
        router_mode=args.router_mode,
        use_shared_complement=not args.disable_shared_complement,
        sar_acceptance_floor=args.sar_acceptance_floor,
        sar_acceptance_init=args.sar_acceptance_init,
        use_sar_acceptance=not args.disable_sar_acceptance,
        use_dual_scale_detail=not args.disable_dual_scale_detail,
        use_evidence_router=not args.disable_evidence_router,
        use_optical_carrier_residual=not args.disable_optical_carrier_residual,
        use_missing_adapter=args.enable_missing_adapter,
        missing_adapter_scale_max=args.missing_adapter_scale_max,
    )
    if getattr(args, "local_reference", None):
        cache = torch.load(args.local_reference, map_location="cpu", weights_only=True)
        if cache["seed"] != args.seed or cache["n"] != 36312 or cache["split"] != "train":
            raise ValueError("B5 requires same-seed US-50 train references")
        for name in ("optical", "msi", "sar"):
            block = getattr(model, name + "_scale")
            ref = cache["means"][name]
            if (cache["encoders"][name] != getattr(args, name + "_purecls_ckpt")
                    or cache["budgets"][name] != block.token_budget
                    or ref.shape != (getattr(model.config, "native_dim_" + name),)
                    or not torch.isfinite(ref).all()):
                raise ValueError("Invalid B5 reference for " + name)
            block.local_reference = ref
    if bool(getattr(args, "transfer_classifier_geometry", True)):
        mapping_checkpoint = torch.load(args.msi_purecls_ckpt, map_location="cpu", weights_only=False)
        source_mappings = mapping_checkpoint.get("label_mappings", {})
        target_mappings = _target_mappings(args.train_csv)
        optical_geometry = _aligned_classifier_geometry(
            args.optical_purecls_ckpt, source_mappings, target_mappings
        )
        model.set_optical_classifier_geometry(optical_geometry)
        model.initialize_discriminative_bridges(
            _aligned_classifier_geometry(args.msi_purecls_ckpt, source_mappings, target_mappings),
            _aligned_classifier_geometry(args.sar_purecls_ckpt, source_mappings, target_mappings),
        )
    if bool(getattr(args, "freeze_full_v9_for_missing", False)):
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name.startswith("missing_adapter."))
    return model.to(device)


def _head_feature(output: Mapping[str, torch.Tensor], head_type: str):
    del head_type
    return output


def _zero_branch_aux(
    model_output: Mapping[str, torch.Tensor],
    head: nn.Module,
    labels: Mapping[str, torch.Tensor],
    args: argparse.Namespace,
) -> torch.Tensor:
    del head, labels, args
    return model_output["image_feature"].new_zeros(())


def _add_arg_if_missing(parser: argparse.ArgumentParser, flag: str, *args, **kwargs) -> None:
    if flag not in parser._option_string_actions:
        parser.add_argument(flag, *args, **kwargs)


def _configure_training_core() -> None:
    warmup_core.VisualCosineHierarchyHead = VisualFusionV9DCarrierHead
    warmup_core.fusion_version_tag = fusion_version_tag
    warmup_core.fusion_display_name = fusion_display_name
    warmup_core.fusion_stage_name = fusion_stage_name
    warmup_core.build_visual_model = build_visual_model
    warmup_core._head_feature = _head_feature
    warmup_core.group_query_hierarchy_aux_loss = _zero_branch_aux
    warmup_core.DEFAULT_WARMUP_CKPT_ROOT = "artifacts/checkpoints/forestclip_fusion/visual_fusion_v9d_cls_50species"
    warmup_core.DEFAULT_WARMUP_EXP_ROOT = "outputs/experiments/forestclip/visual_fusion_v9d_cls_50species"


def build_parser() -> argparse.ArgumentParser:
    _configure_training_core()
    parser = _core_build_parser()
    parser.description = "VisualFusion-v9D discriminative-carrier pure visual classification"
    parser.set_defaults(
        run_name="VisualFusion-v9D-DCC-PUREVIS-CLS",
        output_dir="artifacts/checkpoints/forestclip_fusion/visual_fusion_v9d_cls_50species",
        exp_dir="outputs/experiments/forestclip/visual_fusion_v9d_cls_50species",
        fusion_model_version="v9d",
        encoder_source="purecls_ablation",
        disable_geo=True,
        use_geo_tokens=False,
        use_final_geo_fusion=False,
        encoder_use_geo=False,
        head_type="cosine",
        common_dim=768,
        optical_resize_to=224,
        token_budget_optical=64,
        token_budget_msi=72,
        token_budget_sar=24,
        dropout=0.10,
        train_augment=True,
        aug_rotate90_optical=True,
        aug_rotate90_msi=True,
        aug_rotate90_sar=False,
        aug_flip_optical=True,
        aug_flip_msi=True,
        aug_flip_sar=False,
        visual_ce_weight=1.0,
        species_loss_weight=1.0,
        genus_loss_weight=0.20,
        family_loss_weight=0.10,
        level0_loss_weight=0.03,
        label_smoothing=0.04,
        supcon_weight=0.0,
        cosine_aux_weight=0.0,
        teacher_kl_weight=0.0,
        anchor_feature_weight=0.0,
        group_query_aux_weight=0.0,
        group_query_aux_final_weight=0.0,
        aux_subset_weight=0.0,
        aux_subset_final_weight=0.0,
        subset_gain_weight=0.0,
        missing_consistency_weight=0.0,
        species_hierarchy_consistency_weight=0.0,
        best_top5_weight=0.002,
        best_missing_weight=0.0,
        val_eval_subsets="OMS",
        final_eval_subsets="OMS,OM,OS,MS,O,M,S",
        modality_dropout_p=0.08,
        double_drop_p=0.0,
        ensure_at_least=2,
        mask_images_on_dropout=False,
        protect_optical_dropout=True,
        epochs=12,
        early_stopping_patience=5,
        warmup_epochs=1,
        lr=8.0e-5,
        weight_decay=0.04,
        grad_clip=0.8,
        encoder_unfreeze_policy="none",
        optical_encoder_unfreeze_policy="none",
        msi_encoder_unfreeze_policy="none",
        sar_encoder_unfreeze_policy="none",
        encoder_unfreeze_epoch=999,
    )
    parser.add_argument("--equal_nonnull", action="store_true")
    parser.add_argument("--random_group_seed", type=int)
    parser.add_argument("--local_reference")
    parser.add_argument("--save_test_scores", action="store_true")
    _add_arg_if_missing(parser, "--groups", type=int, default=8)
    _add_arg_if_missing(parser, "--bottleneck", type=int, default=128)
    _add_arg_if_missing(parser, "--fine_bottleneck", type=int, default=96)
    _add_arg_if_missing(parser, "--weak_fine_init", type=float, default=0.35)
    _add_arg_if_missing(parser, "--residual_budget_init", type=float, default=0.14)
    _add_arg_if_missing(parser, "--residual_budget_max", type=float, default=0.38)
    _add_arg_if_missing(parser, "--uncertain_budget_boost", type=float, default=0.30)
    _add_arg_if_missing(parser, "--evidence_temperature", type=float, default=0.08)
    _add_arg_if_missing(parser, "--sar_acceptance_floor", type=float, default=0.10)
    _add_arg_if_missing(parser, "--sar_acceptance_init", type=float, default=0.80)
    _add_arg_if_missing(parser, "--router_mode", choices=["decoupled", "coupled_null", "simple_mlp"], default="coupled_null")
    _add_arg_if_missing(parser, "--disable_shared_complement", action="store_true")
    _add_arg_if_missing(parser, "--disable_sar_acceptance", action="store_true")
    _add_arg_if_missing(parser, "--disable_dual_scale_detail", action="store_true")
    _add_arg_if_missing(parser, "--disable_evidence_router", action="store_true")
    _add_arg_if_missing(parser, "--disable_optical_carrier_residual", action="store_true")
    _add_arg_if_missing(parser, "--enable_missing_residual_head", action="store_true")
    _add_arg_if_missing(parser, "--enable_missing_adapter", action="store_true")
    _add_arg_if_missing(parser, "--missing_adapter_scale_max", type=float, default=0.20)
    _add_arg_if_missing(parser, "--freeze_full_v9_for_missing", action="store_true")
    _add_arg_if_missing(parser, "--pair_correction_max", type=float, default=0.35)
    _add_arg_if_missing(parser, "--pair_uncertainty_floor", type=float, default=0.15)
    _add_arg_if_missing(parser, "--expected_test_samples", type=int, default=4551)
    _add_arg_if_missing(
        parser,
        "--transfer_classifier_geometry",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reuse source-task classifier geometry; disable when expanding the class vocabulary.",
    )
    return parser


def main() -> None:
    _configure_training_core()
    forced = ["--disable_geo", "--no-use_geo_tokens", "--no-use_final_geo_fusion", "--no-encoder_use_geo"]
    present = set(sys.argv[1:])
    for flag in forced:
        if flag not in present:
            sys.argv.append(flag)
    warmup_core.build_parser = build_parser
    _core_main()


if __name__ == "__main__":
    main()
