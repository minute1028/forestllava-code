"""Shared hierarchy and validation utilities for MSI training."""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn

from forestllava.common.data.forest_tif_dataset import ForestTifDataset

LEVELS = ["level0", "level1_family", "level2_genus", "level3_species"]
_GGT_TO_SHORT = {"level0": "level0", "level1_family": "family", "level2_genus": "genus", "level3_species": "species"}


def _to_short_keys(text_data: List[Dict[str, str]]) -> List[Dict[str, str]]:
    return [{_GGT_TO_SHORT.get(k, k): v for k, v in item.items()} for item in text_data]


def build_text_queries(dataset: ForestTifDataset) -> List[Dict[str, str]]:
    """Build taxonomy text queries from the dataset."""
    seen = set()
    queries = []
    for sample in dataset.samples:
        candidate = {"level0": str(sample["csv_row"]["level0"]).strip(),
                     "level1_family": str(sample["csv_row"].get("level1_family", "")).strip(),
                     "level2_genus": str(sample["csv_row"].get("level2_genus", "")).strip(),
                     "level3_species": str(sample["csv_row"].get("level3_species", "")).strip()}
        key = tuple(candidate[f] for f in LEVELS)
        if key in seen:
            continue
        seen.add(key)
        queries.append(candidate)
    return queries


def build_hierarchy_maps(dataset_text_queries: list) -> dict:
    """Build parent-index tensors from taxonomy text queries."""
    # Build the reverse mapping from label text to index.
    species_names = {}
    genus_names = {}
    family_names = {}
    level0_names = {}
    for item in dataset_text_queries:
        sp = item.get("level3_species", "")
        ge = item.get("level2_genus", "")
        fa = item.get("level1_family", "")
        l0 = item.get("level0", "")
        if sp and sp not in species_names:
            species_names[sp] = len(species_names)
        if ge and ge not in genus_names:
            genus_names[ge] = len(genus_names)
        if fa and fa not in family_names:
            family_names[fa] = len(family_names)
        if l0 and l0 not in level0_names:
            level0_names[l0] = len(level0_names)

    # Build the taxonomy mapping from species to genus and higher levels.
    Ns = len(species_names)
    Ng = len(genus_names)
    Nf = len(family_names)
    s2g = torch.full((Ns,), -1, dtype=torch.long)
    g2f = torch.full((Ng,), -1, dtype=torch.long)
    f2l = torch.full((Nf,), -1, dtype=torch.long)

    for item in dataset_text_queries:
        sp = item.get("level3_species", "")
        ge = item.get("level2_genus", "")
        fa = item.get("level1_family", "")
        l0 = item.get("level0", "")
        if sp in species_names and ge in genus_names:
            s2g[species_names[sp]] = genus_names[ge]
        if ge in genus_names and fa in family_names:
            g2f[genus_names[ge]] = family_names[fa]
        if fa in family_names and l0 in level0_names:
            f2l[family_names[fa]] = level0_names[l0]

    return {
        "species_to_genus": s2g,
        "genus_to_family": g2f,
        "family_to_level0": f2l,
    }


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.model = model
        self.decay = decay
        self.shadow: Dict[str, torch.Tensor] = {}
        self._backup: Dict[str, torch.Tensor] = {}
        self._register()

    def _register(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone().detach()

    @torch.no_grad()
    def update(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name].mul_(self.decay).add_(param.data, alpha=1.0 - self.decay)

    def apply(self):
        self._backup = {}
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self._backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name])

    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data.copy_(self._backup[name])


def _finalize_metrics(metric_bucket: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    summary = {}
    for k, v in metric_bucket.items():
        t = v["total"]
        summary[k] = {
            "top1": v["correct_top1"] / t * 100 if t else 0.0,
            "top5": v["correct_top5"] / t * 100 if t else 0.0,
            "total": t,
        }
    return summary


@torch.no_grad()
def validate(model, dataloader, text_queries, label_mappings, device,
             primary_mode: str = "auto", report_both: bool = True):
    """Validate the requested metric and primary evaluation mode."""
    model.eval()

    has_text_encoder = model.ggt_text_encoder is not None
    compute_retrieval = has_text_encoder and (report_both or primary_mode == "retrieval" or primary_mode == "auto")
    compute_head = report_both or primary_mode == "head" or primary_mode == "auto"

    if compute_retrieval and has_text_encoder:
        text_feat = model.ggt_text_encoder(text_queries)
        text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)
    else:
        text_feat = None

    level_to_idx = {}
    for level_key in LEVELS:
        level_to_idx[level_key] = {text[level_key]: i for i, text in enumerate(text_queries)}

    display_names = {"level0": "level0", "level1_family": "family",
                      "level2_genus": "genus", "level3_species": "species"}
    reverse_display_names = {v: k for k, v in display_names.items()}
    retrieval_metrics = {k: {"correct_top1": 0, "correct_top5": 0, "total": 0}
                         for k in display_names.values()}
    head_metrics = {k: {"correct_top1": 0, "correct_top5": 0, "total": 0}
                    for k in display_names.values()}

    alpha_sum = 0.0
    fusion_scale_sum = 0.0
    alpha_count = 0

    for images, text_data, aux_data, img_mask, aux_mask in dataloader:
        images = images.to(device).float()
        img_mask = img_mask.to(device)
        aux_mask = aux_mask.to(device)

        out = model(images, text_data, aux_data, img_mask, aux_mask)
        gf = out["global_feature"]
        gf = gf / gf.norm(dim=-1, keepdim=True)

        sa = out.get("spatial_alpha", 0.0)
        if isinstance(sa, torch.Tensor):
            sa = sa.item() if sa.numel() == 1 else sa.mean().item()
        alpha_sum += sa
        fs = out.get("fusion_residual_scale", 0.0)
        if isinstance(fs, torch.Tensor):
            fs = fs.item() if fs.numel() == 1 else fs.mean().item()
        fusion_scale_sum += fs
        alpha_count += 1

        if text_feat is not None:
            logits = 100.0 * gf @ text_feat.T
            topk = torch.topk(logits, k=min(5, logits.shape[1]), dim=1).indices.cpu().tolist()

            for i in range(len(text_data)):
                target = text_data[i]
                for ggt_key, display_key in display_names.items():
                    target_val = str(target.get(ggt_key, "")).strip()
                    if target_val not in level_to_idx[ggt_key]:
                        continue
                    target_idx = level_to_idx[ggt_key][target_val]
                    pred_vals = [str(text_queries[idx][ggt_key]).strip() for idx in topk[i]]
                    pred_indices = [level_to_idx[ggt_key].get(v, -1) for v in pred_vals]
                    retrieval_metrics[display_key]["correct_top1"] += int(pred_indices[0] == target_idx)
                    retrieval_metrics[display_key]["correct_top5"] += int(target_idx in pred_indices)
                    retrieval_metrics[display_key]["total"] += 1

        if compute_head:
            head_logits = out["logits"]  # {"level0":..., "family":..., "genus":..., "species":...}
            for display_key in display_names.values():
                logits = head_logits[display_key]
                topk = torch.topk(logits, k=min(5, logits.shape[1]), dim=1).indices.cpu().tolist()
                for i in range(len(text_data)):
                    target = text_data[i]
                    ggt_key = reverse_display_names[display_key]
                    target_val = str(target.get(ggt_key, "")).strip()
                    if target_val not in label_mappings[display_key]:
                        continue
                    target_idx = label_mappings[display_key][target_val]
                    head_metrics[display_key]["correct_top1"] += int(topk[i][0] == target_idx)
                    head_metrics[display_key]["correct_top5"] += int(target_idx in topk[i])
                    head_metrics[display_key]["total"] += 1

    retrieval_summary = _finalize_metrics(retrieval_metrics) if text_feat is not None else None
    head_summary = _finalize_metrics(head_metrics) if compute_head else None

    if primary_mode == "auto":
        resolved_primary_mode = "retrieval" if text_feat is not None else "head"
    elif primary_mode == "retrieval" and text_feat is None:
        resolved_primary_mode = "head"
    else:
        resolved_primary_mode = primary_mode

    primary_summary = retrieval_summary if resolved_primary_mode == "retrieval" else head_summary

    if alpha_count > 0:
        spatial_alpha = alpha_sum / alpha_count
        fusion_residual_scale = fusion_scale_sum / alpha_count
    else:
        spatial_alpha = None
        fusion_residual_scale = None

    return {
        "primary_mode": resolved_primary_mode,
        "primary": primary_summary,
        "retrieval": retrieval_summary,
        "head": head_summary,
        "spatial_alpha": spatial_alpha,
        "fusion_residual_scale": fusion_residual_scale,
    }
