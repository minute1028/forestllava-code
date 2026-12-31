"""Standard writer for frozen no-Geo SemAlign feature exports."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import torch
import torch.nn.functional as F


def save_semantic_feature_export(
    output_path: str,
    *,
    sample_ids: Sequence[str],
    visual_features: torch.Tensor,
    text_prototypes: torch.Tensor,
    visual_source: str,
    text_space_id: str,
    source_checkpoint: str,
    split_csv: str,
    species_labels: torch.Tensor | None = None,
) -> Path:
    """Save a strict no-Geo feature export consumed by Geo cache joining."""
    ids = [str(value) for value in sample_ids]
    if len(ids) != len(set(ids)):
        raise RuntimeError("SemAlign feature export contains duplicate sample IDs")
    if visual_features.shape != (len(ids), 512):
        raise RuntimeError(f"Expected visual_features [{len(ids)}, 512], got {tuple(visual_features.shape)}")
    if text_prototypes.ndim != 2 or text_prototypes.size(1) != 512:
        raise RuntimeError("Text prototypes must be [C, 512]")
    payload = {
        "sample_ids": ids,
        "visual_features": F.normalize(visual_features.detach().float().cpu(), dim=-1),
        "text_prototypes": F.normalize(text_prototypes.detach().float().cpu(), dim=-1),
        "metadata": {
            "visual_source": str(visual_source),
            "text_space_id": str(text_space_id),
            "source_checkpoint": str(source_checkpoint),
            "split_csv": str(split_csv),
            "image_side_geo": False,
            "feature_key": "semantic_visual_feature",
            "feature_dim": 512,
            "normalization": "l2",
        },
    }
    if species_labels is not None:
        labels = species_labels.detach().long().cpu()
        if labels.shape != (len(ids),):
            raise RuntimeError(f"Expected species_labels [{len(ids)}], got {tuple(labels.shape)}")
        payload["species_labels"] = labels
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    return output


def validate_no_geo_semantic_output(output: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Extract the aligned visual feature while rejecting image-side Geo keys."""
    forbidden = {"image_geo_feature", "geo_fused_image_feature", "context_geo_feature"}
    present = forbidden.intersection(output)
    if present:
        raise RuntimeError(f"Image-side Geo output is forbidden for semantic cache export: {sorted(present)}")
    feature = output.get("semantic_visual_feature", output.get("image_feature"))
    if not isinstance(feature, torch.Tensor) or feature.ndim != 2 or feature.size(1) != 512:
        raise RuntimeError("SemAlign output must expose semantic_visual_feature/image_feature [B, 512]")
    return F.normalize(feature.float(), dim=-1)


__all__ = ["save_semantic_feature_export", "validate_no_geo_semantic_output"]
