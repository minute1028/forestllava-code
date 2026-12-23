"""Train independent Geo-to-text and post-SemAlign visual-Geo fusion.

The input cache must contain frozen visual semantic features. This trainer has
no image tensor or image encoder argument, so Geo cannot leak into image-side
feature extraction by construction.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from datetime import datetime
from pathlib import Path
from typing import Dict, Mapping

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset

from forest_clip.model.geo import (
    ConflictAwareVisualGeoFusion,
    SemanticGeoFusionConfig,
    VisualGeoSemanticResidualFusion,
    VisualGeoSemanticResidualFusionV3,
    VisualProtectedGeoEvidenceFusion,
    VisualGeoClassLogitExpertFusion,
)


class SemanticGeoCacheDataset(Dataset):
    REQUIRED = {"sample_ids", "visual_features", "geo_values", "geo_mask", "species_labels"}

    def __init__(self, path: str) -> None:
        self.path = str(path)
        data = torch.load(path, map_location="cpu", weights_only=False)
        missing = self.REQUIRED - set(data)
        if missing:
            raise RuntimeError(f"Semantic cache misses fields: {sorted(missing)}")
        self.data = data
        size = len(data["sample_ids"])
        for key in self.REQUIRED - {"sample_ids"}:
            if len(data[key]) != size:
                raise RuntimeError(f"Cache length mismatch for {key}: {len(data[key])} != {size}")
        if len(set(map(str, data["sample_ids"]))) != size:
            raise RuntimeError(f"Duplicate sample IDs in {path}")
        if data["visual_features"].ndim != 2 or data["visual_features"].size(1) != 512:
            raise RuntimeError("visual_features must be [N, 512] frozen SemAlign embeddings")
        if data["geo_values"].shape != data["geo_mask"].shape or data["geo_values"].size(1) != 27:
            raise RuntimeError("geo_values and geo_mask must both be [N, 27]")

    def __len__(self) -> int:
        return len(self.data["sample_ids"])

    def __getitem__(self, index: int) -> Dict[str, object]:
        return {
            "sample_id": str(self.data["sample_ids"][index]),
            "visual_feature": self.data["visual_features"][index].float(),
            "geo_values": self.data["geo_values"][index].float(),
            "geo_mask": self.data["geo_mask"][index].bool(),
            "species_label": self.data["species_labels"][index].long(),
        }

    @property
    def metadata(self) -> Mapping[str, object]:
        return self.data.get("metadata", {})

    @property
    def text_prototypes(self) -> torch.Tensor:
        value = self.data.get("text_prototypes")
        if not isinstance(value, torch.Tensor) or value.ndim != 2 or value.size(1) != 512:
            raise RuntimeError(f"Cache {self.path} must contain text_prototypes [C, 512]")
        return F.normalize(value.float(), dim=-1)

    @property
    def hierarchy_maps(self) -> Mapping[str, torch.Tensor]:
        value = self.data.get("hierarchy_maps")
        if not isinstance(value, Mapping):
            raise RuntimeError(f"Cache {self.path} must contain hierarchy_maps")
        required = {"species_to_genus", "species_to_family", "species_to_level0"}
        if required - set(value):
            raise RuntimeError(f"Cache hierarchy_maps misses {sorted(required - set(value))}")
        return value


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def topk(logits: torch.Tensor, labels: torch.Tensor, k: int) -> float:
    pred = logits.topk(min(k, logits.size(1)), dim=-1).indices
    return 100.0 * float(pred.eq(labels[:, None]).any(dim=-1).float().mean())


def hierarchy_metrics(logits: torch.Tensor, species_labels: torch.Tensor, hierarchy_maps: Mapping[str, torch.Tensor]) -> Dict[str, Dict[str, float]]:
    top5 = logits.topk(min(5, logits.size(1)), dim=-1).indices
    result: Dict[str, Dict[str, float]] = {
        "species": {"top1": topk(logits, species_labels, 1), "top5": topk(logits, species_labels, 5)}
    }
    for level, key in (("genus", "species_to_genus"), ("family", "species_to_family"), ("level0", "species_to_level0")):
        mapping = hierarchy_maps[key].long()
        target = mapping[species_labels]
        pred = mapping[top5]
        result[level] = {
            "top1": 100.0 * float(pred[:, 0].eq(target).float().mean()),
            "top5": 100.0 * float(pred.eq(target[:, None]).any(dim=-1).float().mean()),
        }
    return result


def semantic_logits(feature: torch.Tensor, prototypes: torch.Tensor, temperature: float) -> torch.Tensor:
    return F.normalize(feature, dim=-1) @ F.normalize(prototypes, dim=-1).t() / max(float(temperature), 1e-4)


def fused_logits_from_output(output, prototypes: torch.Tensor, temperature: float) -> torch.Tensor:
    """Return retrieval logits and, when enabled, the geographic class prior."""
    fused = semantic_logits(output["fused_semantic_feature"], prototypes, temperature)
    if "geo_prior_logit" in output and "geo_prior_strength" in output:
        fused = fused + output["geo_prior_strength"] * output["geo_prior_logit"]
    if "decision_logit_correction" in output:
        fused = fused + output["decision_logit_correction"] / max(float(temperature), 1e-4)
    return fused


def class_aware_loss_from_logits(logits: torch.Tensor, labels: torch.Tensor, label_smoothing: float) -> torch.Tensor:
    """Compute prototype image-to-text cross-entropy and class-aware multi-positive text-to-image InfoNCE."""
    image_to_text = F.cross_entropy(logits, labels, label_smoothing=label_smoothing)
    reverse_terms = []
    for class_index in labels.unique():
        positives = labels.eq(class_index)
        class_scores = logits[:, class_index]
        reverse_terms.append(-(torch.logsumexp(class_scores[positives], dim=0) - torch.logsumexp(class_scores, dim=0)))
    text_to_image = torch.stack(reverse_terms).mean() if reverse_terms else image_to_text.new_zeros(())
    return 0.5 * (image_to_text + text_to_image)


def class_aware_bidirectional_alignment_loss(
    feature: torch.Tensor,
    prototypes: torch.Tensor,
    labels: torch.Tensor,
    temperature: float,
    label_smoothing: float,
) -> torch.Tensor:
    """Prototype I2T CE plus class-aware multi-positive T2I InfoNCE."""
    return class_aware_loss_from_logits(semantic_logits(feature, prototypes, temperature), labels, label_smoothing)


def preservation_margin_loss(
    fused: torch.Tensor,
    visual: torch.Tensor,
    prototypes: torch.Tensor,
    labels: torch.Tensor,
    margin: float,
    correct_only: bool = False,
) -> torch.Tensor:
    """Protect frozen visual true-class scores, optionally only when correct."""
    target = labels[:, None]
    fused_logits = semantic_logits(fused, prototypes, 1.0)
    visual_logits = semantic_logits(visual.detach(), prototypes, 1.0)
    penalty = F.relu(
        visual_logits.gather(1, target).squeeze(1)
        + float(margin)
        - fused_logits.gather(1, target).squeeze(1)
    )
    if not correct_only:
        return penalty.mean()
    # Incorrect visual predictions remain free for Geo to rescue.
    visual_correct = visual_logits.argmax(dim=-1).eq(labels)
    return penalty[visual_correct].mean() if bool(visual_correct.any()) else penalty.new_zeros(())


def true_class_margin(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """True-class score minus the strongest competing class score."""
    true_score = logits.gather(1, labels[:, None]).squeeze(1)
    competitors = logits.masked_fill(
        F.one_hot(labels, num_classes=logits.size(1)).bool(), float("-inf")
    ).amax(dim=1)
    return true_score - competitors


def conflict_routing_losses(
    output: Mapping[str, torch.Tensor],
    visual_logits: torch.Tensor,
    geo_logits: torch.Tensor,
    fused_logits: torch.Tensor,
    labels: torch.Tensor,
    route_target_temperature: float,
    route_separation_margin: float,
    protect_margin: float,
    rescue_margin: float,
) -> Dict[str, torch.Tensor]:
    """Supervise routing from Train labels without exposing labels at inference."""
    visual_margin = true_class_margin(visual_logits, labels).detach()
    geo_margin = true_class_margin(geo_logits, labels).detach()
    fused_margin = true_class_margin(fused_logits, labels)
    valid_geo = output["geo_valid_ratio"].gt(0).float()

    target = torch.sigmoid(
        (geo_margin - visual_margin) / max(float(route_target_temperature), 1e-4)
    ) * valid_geo
    acceptance = output.get("geo_acceptance_probability", output["geo_acceptance"])
    acceptance = acceptance.reshape(-1).clamp(1e-5, 1.0 - 1e-5)
    route = F.binary_cross_entropy(acceptance, target)

    visual_correct = visual_logits.argmax(dim=-1).eq(labels)
    geo_better = geo_margin.gt(visual_margin)
    protect = F.relu(visual_margin + float(protect_margin) - fused_margin)
    protect = protect[visual_correct].mean() if bool(visual_correct.any()) else protect.new_zeros(())
    rescue = F.relu(geo_margin + float(rescue_margin) - fused_margin)
    rescue = rescue[geo_better].mean() if bool(geo_better.any()) else rescue.new_zeros(())
    separation = (
        acceptance[geo_better].mean() - acceptance[~geo_better].mean()
        if bool(geo_better.any()) and bool((~geo_better).any())
        else acceptance.new_zeros(())
    )
    route_contrast = F.relu(acceptance.new_tensor(float(route_separation_margin)) - separation)
    return {
        "route": route,
        "route_contrast": route_contrast,
        "rank_protect": protect,
        "rank_rescue": rescue,
        "route_separation": separation,
    }


def forward_loss(
    model: VisualGeoSemanticResidualFusion,
    batch: Mapping[str, torch.Tensor],
    prototypes: torch.Tensor,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    output = model(batch["visual_feature"], batch["geo_values"], batch["geo_mask"], prototypes)
    labels = batch["species_label"]
    geo_logits = semantic_logits(output["geo_feature"], prototypes, args.temperature)
    visual_logits = semantic_logits(output["visual_semantic_feature"], prototypes, args.temperature)
    fused_logits = fused_logits_from_output(output, prototypes, args.temperature)
    geo_ce = class_aware_bidirectional_alignment_loss(
        output["geo_feature"], prototypes, labels, args.temperature, args.label_smoothing
    )
    fused_ce = class_aware_loss_from_logits(fused_logits, labels, args.label_smoothing)
    preserve = preservation_margin_loss(
        output["fused_semantic_feature"], output["visual_semantic_feature"], prototypes, labels,
        args.preserve_margin, getattr(args, "preserve_correct_only", False),
    )
    if getattr(args, "geo_prealign_active", False):
        total = args.geo_ce_weight * geo_ce
    else:
        total = args.fused_ce_weight * fused_ce + args.geo_ce_weight * geo_ce + args.preserve_weight * preserve
        if args.fusion_version in {"conflict_v4", "protected_evidence"}:
            routing = conflict_routing_losses(
                output, visual_logits, geo_logits, fused_logits, labels,
                args.route_target_temperature, args.route_separation_margin,
                args.rank_protect_margin, args.rank_rescue_margin,
            )
            total = (
                total
                + args.route_supervision_weight * routing["route"]
                + args.route_separation_weight * routing["route_contrast"]
                + args.rank_protect_weight * routing["rank_protect"]
                + args.rank_rescue_weight * routing["rank_rescue"]
            )
        else:
            zero = total.new_zeros(())
            routing = {"route": zero, "route_contrast": zero, "rank_protect": zero, "rank_rescue": zero, "route_separation": zero}
    if getattr(args, "geo_prealign_active", False):
        zero = total.new_zeros(())
        routing = {"route": zero, "route_contrast": zero, "rank_protect": zero, "rank_rescue": zero, "route_separation": zero}
    return total, {
        **output, "visual_logits": visual_logits, "geo_logits": geo_logits,
        "fused_logits": fused_logits, "geo_ce": geo_ce, "fused_ce": fused_ce,
        "preserve": preserve, **routing,
    }


@torch.no_grad()
def evaluate(
    model, loader, prototypes, hierarchy_maps, device, args,
    geo_ablation: str = "none", return_predictions: bool = False,
) -> Dict[str, object]:
    model.eval()
    labels_all, visual_all, geo_all, fused_all, gates, strengths = [], [], [], [], [], []
    for raw in loader:
        batch = {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in raw.items()}
        if geo_ablation == "shuffle":
            order = torch.randperm(batch["geo_values"].size(0), device=device)
            batch["geo_values"] = batch["geo_values"][order]
            batch["geo_mask"] = batch["geo_mask"][order]
        elif geo_ablation == "no_geo":
            batch["geo_values"] = torch.zeros_like(batch["geo_values"])
            batch["geo_mask"] = torch.zeros_like(batch["geo_mask"])
        elif geo_ablation == "no_coordinates":
            batch["geo_values"] = batch["geo_values"].clone()
            batch["geo_mask"] = batch["geo_mask"].clone()
            batch["geo_values"][:, :2] = 0.0
            batch["geo_mask"][:, :2] = False
        elif geo_ablation != "none":
            raise ValueError(f"Unsupported geo_ablation={geo_ablation}")
        output = model(batch["visual_feature"], batch["geo_values"], batch["geo_mask"], prototypes)
        labels_all.append(batch["species_label"].cpu())
        visual_all.append(semantic_logits(output["visual_semantic_feature"], prototypes, args.temperature).cpu())
        geo_all.append(semantic_logits(output["geo_feature"], prototypes, args.temperature).cpu())
        fused_all.append(fused_logits_from_output(output, prototypes, args.temperature).cpu())
        gates.append(output["geo_acceptance"].cpu())
        if "geo_prior_strength" in output:
            strengths.append(output["geo_prior_strength"].cpu())
    labels = torch.cat(labels_all)
    result: Dict[str, object] = {}
    for name, parts in (("visual", visual_all), ("geo", geo_all), ("fused", fused_all)):
        logits = torch.cat(parts)
        metrics = hierarchy_metrics(logits, labels, hierarchy_maps)
        result[name] = metrics
        result[f"{name}_top1"] = metrics["species"]["top1"]
        result[f"{name}_top5"] = metrics["species"]["top5"]
    result["geo_acceptance_mean"] = float(torch.cat(gates).mean())
    gate_values = torch.cat(gates)
    result["geo_acceptance_std"] = float(gate_values.std(unbiased=False))
    result["geo_acceptance_min"] = float(gate_values.min())
    result["geo_acceptance_max"] = float(gate_values.max())
    visual_logits = torch.cat(visual_all)
    geo_logits = torch.cat(geo_all)
    fused_logits = torch.cat(fused_all)
    visual_correct = visual_logits.argmax(1).eq(labels)
    geo_correct = geo_logits.argmax(1).eq(labels)
    fused_correct = fused_logits.argmax(1).eq(labels)
    recoverable = (~visual_correct) & geo_correct
    result["visual_to_fused_rescued"] = int(((~visual_correct) & fused_correct).sum())
    result["visual_to_fused_damaged"] = int((visual_correct & (~fused_correct)).sum())
    result["geo_recoverable_samples"] = int(recoverable.sum())
    result["geo_recoverable_accuracy"] = 100.0 * float((recoverable & fused_correct).sum()) / max(int(recoverable.sum()), 1)
    result["acceptance_geo_better_mean"] = float(gate_values[(~visual_correct) & geo_correct].mean()) if bool(recoverable.any()) else 0.0
    harmful = visual_correct & (~geo_correct)
    result["acceptance_visual_better_mean"] = float(gate_values[harmful].mean()) if bool(harmful.any()) else 0.0
    if strengths:
        result["geo_prior_strength_mean"] = float(torch.cat(strengths).mean())
    result["samples"] = int(labels.numel())
    if return_predictions:
        result["_predictions"] = {
            "labels": labels,
            "visual_logits": visual_logits,
            "geo_logits": geo_logits,
            "fused_logits": fused_logits,
            "geo_acceptance": gate_values,
        }
    return result


def validate_cache_contract(train_ds, val_ds, test_ds, expected_val: int, expected_test: int) -> None:
    if len(val_ds) != expected_val or len(test_ds) != expected_test:
        raise RuntimeError(f"Formal cache sizes must be val/test={expected_val}/{expected_test}, got {len(val_ds)}/{len(test_ds)}")
    train_meta = train_ds.metadata
    for split, dataset in (("val", val_ds), ("test", test_ds)):
        if dataset.metadata.get("text_space_id") != train_meta.get("text_space_id"):
            raise RuntimeError(f"{split} cache uses a different frozen text space")
        if dataset.metadata.get("visual_source") != train_meta.get("visual_source"):
            raise RuntimeError(f"{split} cache uses a different SemAlign visual source")
        if not torch.allclose(train_ds.text_prototypes, dataset.text_prototypes, atol=1e-6, rtol=0):
            raise RuntimeError(f"{split} cache text prototypes differ from training")
        for key, value in train_ds.hierarchy_maps.items():
            if not torch.equal(value, dataset.hierarchy_maps[key]):
                raise RuntimeError(f"{split} cache hierarchy map differs for {key}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--train_cache", required=True)
    parser.add_argument("--val_cache", required=True)
    parser.add_argument("--test_cache", required=True)
    parser.add_argument("--run_name", required=True)
    parser.add_argument("--source_type", choices=["single_modal", "fusion"], required=True)
    parser.add_argument("--output_dir", default="artifacts/checkpoints/forestclip_geo/semalign_geo_fusion_50species")
    parser.add_argument("--exp_dir", default="outputs/experiments/forestclip/semalign_geo_fusion_50species")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--weight_decay", type=float, default=0.04)
    parser.add_argument("--warmup_epochs", type=int, default=3)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.10)
    parser.add_argument("--label_smoothing", type=float, default=0.03)
    parser.add_argument("--fused_ce_weight", type=float, default=1.0)
    parser.add_argument("--geo_ce_weight", type=float, default=0.35)
    parser.add_argument("--preserve_weight", type=float, default=0.08)
    parser.add_argument("--preserve_margin", type=float, default=0.01)
    parser.add_argument("--preserve_correct_only", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--residual_scale_init", type=float, default=0.20)
    parser.add_argument("--residual_scale_max", type=float, default=0.65)
    parser.add_argument("--hidden_dim", type=int, default=192)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--gate_floor", type=float, default=0.02)
    parser.add_argument("--geo_mix_init", type=float, default=0.30)
    parser.add_argument("--geo_mix_delta_max", type=float, default=0.20)
    parser.add_argument(
        "--fusion_version",
        choices=["v1", "v3", "conflict_v4", "protected_evidence", "class_logit_expert"],
        default="v1",
    )
    parser.add_argument("--geo_prior_temperature", type=float, default=0.10)
    parser.add_argument("--geo_prior_strength_init", type=float, default=0.6)
    parser.add_argument("--geo_prior_strength_max", type=float, default=2.0)
    parser.add_argument("--uncertainty_gate_hidden", type=int, default=24)
    parser.add_argument("--acceptance_max", type=float, default=0.42)
    parser.add_argument("--route_supervision_weight", type=float, default=0.0)
    parser.add_argument("--route_target_temperature", type=float, default=0.25)
    parser.add_argument("--route_separation_weight", type=float, default=0.0)
    parser.add_argument("--route_separation_margin", type=float, default=0.08)
    parser.add_argument("--rank_protect_weight", type=float, default=0.0)
    parser.add_argument("--rank_rescue_weight", type=float, default=0.0)
    parser.add_argument("--rank_protect_margin", type=float, default=0.0)
    parser.add_argument("--rank_rescue_margin", type=float, default=0.0)
    parser.add_argument("--selection_top5_weight", type=float, default=0.01)
    parser.add_argument("--geo_prealign_epochs", type=int, default=3)
    parser.add_argument("--expected_val_samples", type=int, default=4552)
    parser.add_argument("--expected_test_samples", type=int, default=4551)
    return parser


def parse_args() -> argparse.Namespace:
    parser = build_parser()
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", default=None)
    config_probe, _ = config_parser.parse_known_args()
    if config_probe.config:
        data = yaml.safe_load(Path(config_probe.config).read_text(encoding="utf-8")) or {}
        defaults: Dict[str, object] = {}
        for section in ("training", "model", "loss", "protocol", "paths"):
            values = data.get(section, {})
            if isinstance(values, Mapping):
                defaults.update(values)
        parser.set_defaults(**defaults)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = SemanticGeoCacheDataset(args.train_cache)
    val_ds = SemanticGeoCacheDataset(args.val_cache)
    test_ds = SemanticGeoCacheDataset(args.test_cache)
    validate_cache_contract(train_ds, val_ds, test_ds, args.expected_val_samples, args.expected_test_samples)
    train_loader = DataLoader(train_ds, args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, args.batch_size, shuffle=False, num_workers=args.num_workers)
    prototypes = train_ds.text_prototypes.to(device)

    config = SemanticGeoFusionConfig(
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        residual_scale_init=args.residual_scale_init,
        residual_scale_max=args.residual_scale_max,
        gate_floor=args.gate_floor,
        geo_mix_init=args.geo_mix_init,
        geo_mix_delta_max=args.geo_mix_delta_max,
        geo_prior_temperature=args.geo_prior_temperature,
        geo_prior_strength_init=args.geo_prior_strength_init,
        geo_prior_strength_max=args.geo_prior_strength_max,
        uncertainty_gate_hidden=args.uncertainty_gate_hidden,
        acceptance_max=args.acceptance_max,
    )
    if args.fusion_version == "v3":
        model = VisualGeoSemanticResidualFusionV3(config).to(device)
    elif args.fusion_version == "conflict_v4":
        if args.source_type != "fusion":
            raise RuntimeError("conflict_v4 is reserved for the ForestFusion semantic source")
        model = ConflictAwareVisualGeoFusion(config).to(device)
    elif args.fusion_version == "protected_evidence":
        if args.source_type != "fusion":
            raise RuntimeError("protected_evidence is reserved for the ForestFusion semantic source")
        model = VisualProtectedGeoEvidenceFusion(config).to(device)
    elif args.fusion_version == "class_logit_expert":
        model = VisualGeoClassLogitExpertFusion(config).to(device)
    else:
        model = VisualGeoSemanticResidualFusion(config).to(device)
    model.geo_encoder.normalizer.fit(train_ds.data["geo_values"], train_ds.data["geo_mask"])
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, len(train_loader) * args.epochs)
    warmup_steps = max(1, len(train_loader) * args.warmup_epochs)
    scheduler = LambdaLR(optimizer, lambda step: min((step + 1) / warmup_steps, 1.0) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * max(step - warmup_steps, 0) / max(total_steps - warmup_steps, 1)))))

    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    run_dir = Path(args.exp_dir) / args.run_name / f"{timestamp}_{args.run_name}"
    ckpt_dir = Path(args.output_dir) / args.run_name / f"{timestamp}_{args.run_name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_score, best_epoch, patience, history = -1.0, 0, 0, []
    for epoch in range(1, args.epochs + 1):
        args.geo_prealign_active = epoch <= int(args.geo_prealign_epochs)
        if hasattr(model, "geo_adapter"):
            for parameter in model.geo_adapter.parameters():
                parameter.requires_grad_(not args.geo_prealign_active)
        if hasattr(model, "acceptance"):
            for parameter in model.acceptance.parameters():
                parameter.requires_grad_(not args.geo_prealign_active)
        if hasattr(model, "residual_scale_logit"):
            model.residual_scale_logit.requires_grad_(not args.geo_prealign_active)
        if hasattr(model, "geo_mix_logit"):
            model.geo_mix_logit.requires_grad_(not args.geo_prealign_active)
        if hasattr(model, "geo_mix_raw"):
            model.geo_mix_raw.requires_grad_(not args.geo_prealign_active)
        if hasattr(model, "prior_strength_head"):
            for parameter in model.prior_strength_head.parameters():
                parameter.requires_grad_(not args.geo_prealign_active)
            model.prior_strength_base_logit.requires_grad_(not args.geo_prealign_active)
        if hasattr(model, "expert_router"):
            for parameter in model.expert_router.parameters():
                parameter.requires_grad_(not args.geo_prealign_active)
            model.class_geo_scale_logit.requires_grad_(not args.geo_prealign_active)
            model.expert_strength_raw.requires_grad_(not args.geo_prealign_active)
        model.train()
        running = {
            "loss": 0.0, "geo_ce": 0.0, "fused_ce": 0.0, "preserve": 0.0,
            "route": 0.0, "route_contrast": 0.0, "rank_protect": 0.0, "rank_rescue": 0.0,
            "route_separation": 0.0,
        }
        for raw in train_loader:
            batch = {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in raw.items()}
            loss, output = forward_loss(model, batch, prototypes, args)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.8)
            optimizer.step()
            scheduler.step()
            running["loss"] += float(loss.detach())
            for key in ("geo_ce", "fused_ce", "preserve", "route", "route_contrast", "rank_protect", "rank_rescue", "route_separation"):
                running[key] += float(output[key].detach())
        running = {key: value / max(len(train_loader), 1) for key, value in running.items()}
        val = evaluate(model, val_loader, prototypes, train_ds.hierarchy_maps, device, args)
        score = val["fused_top1"] + args.selection_top5_weight * val["fused_top5"]
        history.append({"epoch": epoch, "train": running, "val": val, "score": score})
        phase = "geo-text-prealign" if args.geo_prealign_active else "visual-geo-joint"
        print(f"[E{epoch:03d}] phase={phase} loss={running['loss']:.4f} val={val['fused_top1']:.2f}/{val['fused_top5']:.2f} visual={val['visual_top1']:.2f} geo={val['geo_top1']:.2f} gate={val['geo_acceptance_mean']:.3f}")
        if not args.geo_prealign_active and score > best_score:
            best_score, best_epoch, patience = score, epoch, 0
            torch.save({
                "stage": "post_semalign_independent_geo_semantic_fusion",
                "source_type": args.source_type,
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "text_prototypes": prototypes.cpu(),
                "cache_metadata": dict(train_ds.metadata),
                "config": vars(args),
                "val_metrics": val,
            }, ckpt_dir / "best_model.pth")
        elif not args.geo_prealign_active:
            patience += 1
            if patience >= args.patience:
                break

    checkpoint = torch.load(ckpt_dir / "best_model.pth", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    val = evaluate(model, val_loader, prototypes, train_ds.hierarchy_maps, device, args)
    test = evaluate(
        model, test_loader, prototypes, train_ds.hierarchy_maps, device, args,
        return_predictions=True,
    )
    shuffled_geo_test = evaluate(
        model, test_loader, prototypes, train_ds.hierarchy_maps, device, args,
        geo_ablation="shuffle", return_predictions=True,
    )
    no_coordinate_test = evaluate(
        model, test_loader, prototypes, train_ds.hierarchy_maps, device, args,
        geo_ablation="no_coordinates", return_predictions=True,
    )
    prediction_artifact = {
        "sample_ids": list(map(str, test_ds.data["sample_ids"])),
        "conditions": {
            "normal": test.pop("_predictions"),
            "shuffled_geo": shuffled_geo_test.pop("_predictions"),
            "no_coordinates": no_coordinate_test.pop("_predictions"),
        },
        "checkpoint": str(ckpt_dir / "best_model.pth"),
        "test_cache": args.test_cache,
        "seed": args.seed,
    }
    torch.save(prediction_artifact, run_dir / "test_predictions.pt")
    result = {
        "run_name": args.run_name,
        "stage": "post_semalign_independent_geo_semantic_fusion",
        "source_type": args.source_type,
        "best_epoch": best_epoch,
        "best_val_score": best_score,
        "val_metrics": val,
        "test_metrics": test,
        "shuffled_geo_test": shuffled_geo_test,
        "no_coordinate_test": no_coordinate_test,
        "history": history,
        "checkpoint": str(ckpt_dir / "best_model.pth"),
        "config": vars(args),
        "contract": {
            "image_side_geo": False,
            "visual_features_frozen": True,
            "fusion_level": "post_semalign_feature_space",
            "retrieval_decision": (
                "class_conditional_geo_logit_expert"
                if args.fusion_version == "class_logit_expert" else "fused_semantic_feature"
            ),
            "llm_semantic_feature": "v1_fused_semantic_feature",
            "text_tower": "shared_frozen_GGT_via_cached_prototypes",
            "test_used_for_selection": False,
        },
    }
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = [
        f"# {args.run_name}", "", "- image_side_geo: `false`", "- visual_features: `frozen cached SemAlign embeddings`",
        f"- fusion_version: `{args.fusion_version}`",
        f"- best_epoch: `{best_epoch}`", f"- val fused Top-1/Top-5: `{val['fused_top1']:.2f}/{val['fused_top5']:.2f}`",
        f"- test fused Top-1/Top-5: `{test['fused_top1']:.2f}/{test['fused_top5']:.2f}`",
        f"- test visual-only Top-1/Top-5: `{test['visual_top1']:.2f}/{test['visual_top5']:.2f}`",
        f"- test geo-only Top-1/Top-5: `{test['geo_top1']:.2f}/{test['geo_top5']:.2f}`",
        f"- test geo gate mean: `{test['geo_acceptance_mean']:.3f}`",
        f"- test visual-error rescued / visual-correct damaged: `{test['visual_to_fused_rescued']}` / `{test['visual_to_fused_damaged']}`",
        f"- test Geo-recoverable accuracy: `{test['geo_recoverable_accuracy']:.2f}%` over `{test['geo_recoverable_samples']}` samples",
        f"- test acceptance (Geo-better / visual-better): `{test['acceptance_geo_better_mean']:.3f}` / `{test['acceptance_visual_better_mean']:.3f}`",
        f"- shuffled-Geo test Top-1/Top-5: `{shuffled_geo_test['fused_top1']:.2f}/{shuffled_geo_test['fused_top5']:.2f}`",
        f"- no-coordinate test Top-1/Top-5: `{no_coordinate_test['fused_top1']:.2f}/{no_coordinate_test['fused_top5']:.2f}`",
    ]
    if "geo_prior_strength_mean" in test:
        summary.insert(9, f"- test geo prior strength mean: `{test['geo_prior_strength_mean']:.3f}`")
    (run_dir / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print(f"Saved: {run_dir}")


if __name__ == "__main__":
    main()
