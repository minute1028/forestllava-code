"""Frozen-checkpoint evaluation utilities for AutoGeo ablations."""

from __future__ import annotations

from typing import Any, Mapping

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from forestllava.stage3_semalign_geo.geo.train import (
    fused_logits_from_output,
    hierarchy_metrics,
    semantic_logits,
)


def deterministic_permutation(size: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(int(seed))
    return torch.randperm(size, generator=generator)


@torch.no_grad()
def evaluate_condition(
    model: torch.nn.Module,
    dataset: Any,
    prototypes: torch.Tensor,
    hierarchy_maps: Mapping[str, torch.Tensor],
    device: torch.device,
    *,
    condition: str,
    batch_size: int,
    num_workers: int,
    temperature: float,
    seed: int,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    permutation = deterministic_permutation(len(dataset), seed) if condition == "perturbed_geo" else None
    offset = 0
    collected: dict[str, list[torch.Tensor]] = {
        key: [] for key in ("labels", "visual_logits", "fused_logits", "fused_features", "gates")
    }
    for raw in loader:
        visual = raw["visual_feature"].to(device)
        values = raw["geo_values"].to(device)
        mask = raw["geo_mask"].to(device)
        labels = raw["species_label"].long()
        if condition == "no_geo":
            values, mask = torch.zeros_like(values), torch.zeros_like(mask)
        elif condition == "perturbed_geo":
            indices = permutation[offset:offset + len(labels)]
            values = dataset.data["geo_values"][indices].to(device).float()
            mask = dataset.data["geo_mask"][indices].to(device).bool()
        # All remaining conditions use the Geo values and masks stored in their cache.
        output = model(visual, values, mask, prototypes)
        collected["labels"].append(labels.cpu())
        collected["visual_logits"].append(
            semantic_logits(output["visual_semantic_feature"], prototypes, temperature).cpu()
        )
        collected["fused_logits"].append(
            fused_logits_from_output(output, prototypes, temperature).cpu()
        )
        collected["fused_features"].append(output["fused_semantic_feature"].cpu())
        collected["gates"].append(output["geo_acceptance"].flatten().cpu())
        offset += len(labels)
    tensors = {key: torch.cat(parts) for key, parts in collected.items()}
    metrics = hierarchy_metrics(tensors["fused_logits"], tensors["labels"], hierarchy_maps)
    visual_metrics = hierarchy_metrics(tensors["visual_logits"], tensors["labels"], hierarchy_maps)
    gates = tensors["gates"]
    result = {
        "retrieval": metrics,
        "species_top1": metrics["species"]["top1"],
        "species_top5": metrics["species"]["top5"],
        "visual_retrieval": visual_metrics,
        "geo_acceptance": {
            "mean": float(gates.mean()),
            "std": float(gates.std(unbiased=False)),
            "min": float(gates.min()),
            "max": float(gates.max()),
        },
    }
    return result, tensors


def compare_outputs(first: Mapping[str, torch.Tensor], second: Mapping[str, torch.Tensor]) -> dict[str, float]:
    first_logits, second_logits = first["fused_logits"], second["fused_logits"]
    first_top5 = first_logits.topk(min(5, first_logits.size(1)), dim=1).indices
    second_top5 = second_logits.topk(min(5, second_logits.size(1)), dim=1).indices
    first_probs, second_probs = first_logits.softmax(1), second_logits.softmax(1)
    first_best = first_logits.argmax(1)
    first_margin = first_logits.topk(min(2, first_logits.size(1)), dim=1).values
    second_margin = second_logits.topk(min(2, second_logits.size(1)), dim=1).values
    margin_a = first_margin[:, 0] - (first_margin[:, 1] if first_margin.size(1) > 1 else 0)
    margin_b = second_margin[:, 0] - (second_margin[:, 1] if second_margin.size(1) > 1 else 0)
    overlap = first_top5.unsqueeze(2).eq(second_top5.unsqueeze(1)).any(2).float().mean(1)
    return {
        "top1_agreement": float(first_logits.argmax(1).eq(second_logits.argmax(1)).float().mean()),
        "top5_exact_set_agreement": float(
            first_top5.sort(1).values.eq(second_top5.sort(1).values).all(1).float().mean()
        ),
        "top5_mean_overlap": float(overlap.mean()),
        "first_top_candidate_probability_mae": float(
            (first_probs.gather(1, first_best[:, None]) - second_probs.gather(1, first_best[:, None])).abs().mean()
        ),
        "top1_top2_margin_mae": float((margin_a - margin_b).abs().mean()),
        "fused_semantic_cosine_mean": float(
            F.cosine_similarity(first["fused_features"], second["fused_features"], dim=1).mean()
        ),
        "geo_gate_mae": float((first["gates"] - second["gates"]).abs().mean()),
        "visual_logits_max_abs_error": float((first["visual_logits"] - second["visual_logits"]).abs().max()),
    }
