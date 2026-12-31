"""Export Stage-4 semantic evidence caches from a Geo calibration checkpoint.

The input caches are produced by ``forestllava.stage3_semalign_geo.tools.build_semantic_geo_cache``
and contain frozen SemAlign ``visual_features``, 27-D ``geo_values``/``geo_mask``,
``species_labels``, ``text_prototypes`` and ``hierarchy_maps``. The Geo
calibration model stays frozen; this tool runs it once per split and writes the
semantic evidence caches consumed by Stage-4 language-model training.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Mapping

import torch
import torch.nn.functional as F

from forestllava.stage3_semalign_geo.geo import SemanticGeoFusionConfig, VisualGeoSemanticResidualFusion
from forestllava.stage3_semalign_geo.geo.train import (
    SemanticGeoCacheDataset,
    fused_logits_from_output,
    semantic_logits,
)
from forestllava.stage4_language.data.semantic_cache import FRONTEND_VERSION, prototype_fingerprint


def _build_model(checkpoint: Mapping[str, object]) -> torch.nn.Module:
    cfg_dict = checkpoint.get("config", {}) or {}
    config = SemanticGeoFusionConfig(
        hidden_dim=int(cfg_dict.get("hidden_dim", 192)),
        dropout=float(cfg_dict.get("dropout", 0.10)),
        residual_scale_init=float(cfg_dict.get("residual_scale_init", 0.20)),
        residual_scale_max=float(cfg_dict.get("residual_scale_max", 0.65)),
        gate_floor=float(cfg_dict.get("gate_floor", 0.02)),
        geo_mix_init=float(cfg_dict.get("geo_mix_init", 0.30)),
        geo_mix_delta_max=float(cfg_dict.get("geo_mix_delta_max", 0.20)),
        geo_prior_temperature=float(cfg_dict.get("geo_prior_temperature", 0.10)),
        geo_prior_strength_init=float(cfg_dict.get("geo_prior_strength_init", 0.6)),
        geo_prior_strength_max=float(cfg_dict.get("geo_prior_strength_max", 2.0)),
        uncertainty_gate_hidden=int(cfg_dict.get("uncertainty_gate_hidden", 24)),
        acceptance_max=float(cfg_dict.get("acceptance_max", 0.42)),
    )
    version = str(cfg_dict.get("fusion_version", "v1"))
    if version not in {"v1", ""}:
        raise RuntimeError(f"Semantic evidence cache export requires fusion_version='v1', got {version!r}")
    if cfg_dict.get("image_side_geo") is not False or cfg_dict.get("visual_features_frozen") is not True:
        raise RuntimeError(
            "Geo checkpoint must declare image_side_geo=false and visual_features_frozen=true"
        )
    model = VisualGeoSemanticResidualFusion(config)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model


def _load_species_taxonomy(profile_path: str, species_names) -> Dict[str, Dict[str, str]]:
    """Read stable taxonomy fields from the species profile JSON."""
    taxonomy: Dict[str, Dict[str, str]] = {}
    if not profile_path or not Path(profile_path).exists():
        return taxonomy
    profiles = json.loads(Path(profile_path).read_text(encoding="utf-8"))
    for name in species_names:
        entry = profiles.get(name, {}) if isinstance(profiles, Mapping) else {}
        taxonomy[name] = {
            "genus": str(entry.get("genus", "")),
            "family": str(entry.get("family", "")),
            "life_form": str(entry.get("life_form", entry.get("lifeform", entry.get("level0", "")))),
            "common_name": str(entry.get("common_name", "")),
        }
    return taxonomy


def _species_names_from_metadata(metadata: Mapping[str, object], count: int) -> list[str]:
    """Resolve the exact prototype order; never invent placeholder class names."""
    direct = list(metadata.get("species_names") or [])
    if len(direct) == count:
        return [str(name) for name in direct]
    mappings = metadata.get("class_mappings", {})
    species = mappings.get("species", {}) if isinstance(mappings, Mapping) else {}
    if isinstance(species, Mapping) and len(species) == count:
        names: list[str | None] = [None] * count
        for name, index in species.items():
            idx = int(index)
            if idx < 0 or idx >= count or names[idx] is not None:
                raise RuntimeError("Invalid or duplicate species index in Geo cache metadata")
            names[idx] = str(name)
        if all(name is not None for name in names):
            return [str(name) for name in names]
    raise RuntimeError(
        "Geo cache does not provide an exact species-name/prototype order. "
        "Refusing to generate placeholder names because that corrupts Top-K and SFT targets."
    )


@torch.no_grad()
def export_split(
    model: torch.nn.Module,
    dataset: SemanticGeoCacheDataset,
    device: torch.device,
    temperature: float,
    available_modalities: str,
    species_names,
    taxonomy: Mapping[str, Mapping[str, str]],
    source_checkpoint: str,
    source_cache: str,
    batch_size: int = 256,
) -> Dict[str, object]:
    prototypes = dataset.text_prototypes.to(device)
    n = len(dataset)
    fields = {k: [] for k in (
        "visual_semantic_features", "geo_semantic_features", "fused_semantic_features",
        "geo_acceptance", "geo_valid_ratio", "visual_logits", "geo_logits", "fused_logits",
    )}
    sample_ids, labels = [], []
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)
    for raw in loader:
        visual = raw["visual_feature"].to(device)
        geo_values = raw["geo_values"].to(device)
        geo_mask = raw["geo_mask"].to(device)
        output = model(visual, geo_values, geo_mask, prototypes)
        fields["visual_semantic_features"].append(F.normalize(output["visual_semantic_feature"], dim=-1).cpu())
        fields["geo_semantic_features"].append(F.normalize(output["geo_feature"], dim=-1).cpu())
        fields["fused_semantic_features"].append(F.normalize(output["fused_semantic_feature"], dim=-1).cpu())
        fields["geo_acceptance"].append(output["geo_acceptance"].reshape(-1, 1).cpu())
        fields["geo_valid_ratio"].append(output["geo_valid_ratio"].reshape(-1).cpu())
        fields["visual_logits"].append(semantic_logits(output["visual_semantic_feature"], prototypes, temperature).cpu())
        fields["geo_logits"].append(semantic_logits(output["geo_feature"], prototypes, temperature).cpu())
        fields["fused_logits"].append(fused_logits_from_output(output, prototypes, temperature).cpu())
        sample_ids.extend(list(raw["sample_id"]))
        labels.append(raw["species_label"].cpu())

    stacked = {key: torch.cat(value, dim=0) for key, value in fields.items()}
    hierarchy = {k: v for k, v in dataset.hierarchy_maps.items()}
    species_index = {name: i for i, name in enumerate(species_names)}
    cache = {
        "sample_ids": [str(s) for s in sample_ids],
        "available_modalities": [available_modalities] * n,
        "visual_semantic_features": stacked["visual_semantic_features"],
        "geo_semantic_features": stacked["geo_semantic_features"],
        "fused_semantic_features": stacked["fused_semantic_features"],
        "geo_acceptance": stacked["geo_acceptance"],
        "geo_valid_ratio": stacked["geo_valid_ratio"],
        "visual_logits": stacked["visual_logits"],
        "geo_logits": stacked["geo_logits"],
        "fused_logits": stacked["fused_logits"],
        "species_labels": torch.cat(labels, dim=0),
        "text_prototypes": dataset.text_prototypes.cpu(),
        "species_index": species_index,
        "hierarchy_maps": hierarchy,
        "metadata": {
            "image_side_geo": False,
            "feature_dim": 512,
            "normalization": "l2",
            "available_modalities": available_modalities,
            "temperature": temperature,
            "species_names": list(species_names),
            "species_taxonomy": dict(taxonomy),
            "text_space_id": dict(dataset.metadata).get("text_space_id"),
            "visual_source": dict(dataset.metadata).get("visual_source"),
            "source_checkpoint": str(source_checkpoint),
            "source_cache": str(source_cache),
            "split_csv": dict(dataset.metadata).get("split_csv"),
            "frontend_version": FRONTEND_VERSION,
            "llm_main_feature": "fused_semantic_features",
            "llm_geo_feature": "geo_semantic_features",
            "candidate_logits": "fused_logits",
        },
    }
    cache["metadata"]["prototype_order_fingerprint"] = prototype_fingerprint(
        cache["text_prototypes"], species_index
    )
    return cache


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geo_checkpoint", required=True, help="Geo calibration checkpoint")
    parser.add_argument("--train_cache", required=True, help="Stage-3 Geo cache for the training split")
    parser.add_argument("--val_cache", required=True, help="Stage-3 Geo cache for the validation split")
    parser.add_argument("--test_cache", required=True, help="Stage-3 Geo cache for the test split")
    parser.add_argument(
        "--species_profile",
        default="data/forestllava_dataset/标签/species_profiles_50.json",
        help="Species profile JSON providing genus/family/life-form metadata",
    )
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--available_modalities", default="OMS")
    parser.add_argument("--temperature", type=float, default=0.10)
    parser.add_argument("--batch_size", type=int, default=256)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.geo_checkpoint, map_location="cpu", weights_only=False)
    model = _build_model(checkpoint).to(device)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for split, path in (("train", args.train_cache), ("val", args.val_cache), ("test", args.test_cache)):
        dataset = SemanticGeoCacheDataset(path)
        species_names = _species_names_from_metadata(
            dict(dataset.metadata), dataset.text_prototypes.size(0)
        )
        taxonomy = _load_species_taxonomy(args.species_profile, species_names)
        cache = export_split(
            model, dataset, device, args.temperature, args.available_modalities,
            species_names, taxonomy, args.geo_checkpoint, path, args.batch_size,
        )
        torch.save(cache, output_dir / f"{split}.pt")
        print(f"saved {split}: {len(cache['sample_ids'])} samples -> {output_dir / f'{split}.pt'}")


if __name__ == "__main__":
    main()
