"""Evaluate a frozen Geo checkpoint with one independently built AutoGeo cache."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from forestllava.autogeo.config import load_config
from forestllava.autogeo.evaluation import compare_outputs, evaluate_condition
from forestllava.autogeo.schema import atomic_json_write
from forestllava.stage3_semalign_geo.geo import SemanticGeoFusionConfig, VisualGeoSemanticResidualFusion
from forestllava.stage3_semalign_geo.geo.train import SemanticGeoCacheDataset


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _assert_aligned(stored: SemanticGeoCacheDataset, automatic: SemanticGeoCacheDataset) -> None:
    for key in ("sample_ids", "species_labels", "visual_features", "text_prototypes"):
        left, right = stored.data[key], automatic.data[key]
        equal = torch.equal(left, right) if isinstance(left, torch.Tensor) else list(map(str, left)) == list(map(str, right))
        if not equal:
            raise RuntimeError(f"StoredGeo and AutoGeo caches differ in {key}")
    for key, left in stored.hierarchy_maps.items():
        if not torch.equal(left, automatic.hierarchy_maps[key]):
            raise RuntimeError(f"StoredGeo and AutoGeo hierarchy differ in {key}")
    if automatic.metadata.get("geo_source") != "autogeo_geotiff_center_plus_independent_environment":
        raise RuntimeError("Refusing an AutoGeo cache without the independent provider contract")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    paths, evaluation = config["paths"], config["evaluation"]
    condition_name = str(evaluation.get("condition_name", "autogeo"))
    if condition_name in {"no_geo", "stored_geo", "perturbed_geo"}:
        raise RuntimeError(f"Reserved AutoGeo condition name: {condition_name}")
    checkpoint_path = Path(paths["checkpoint"])
    requested_device = str(evaluation.get("device", "auto"))
    device = torch.device(
        "cuda" if requested_device == "auto" and torch.cuda.is_available() else
        "cpu" if requested_device == "auto" else requested_device
    )
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if checkpoint.get("source_type") != "fusion":
        raise RuntimeError("Formal AutoGeo ablation requires the frozen ForestFusion Geo checkpoint")
    values = checkpoint.get("config", {})
    if isinstance(values.get("config"), dict):
        values = values["config"]
    model_config = SemanticGeoFusionConfig(
        hidden_dim=int(values.get("hidden_dim", 192)), dropout=float(values.get("dropout", 0.1)),
        residual_scale_init=float(values.get("residual_scale_init", 0.2)),
        residual_scale_max=float(values.get("residual_scale_max", 0.65)),
        gate_floor=float(values.get("gate_floor", 0.02)),
        geo_mix_init=float(values.get("geo_mix_init", 0.3)),
        geo_mix_delta_max=float(values.get("geo_mix_delta_max", 0.2)),
    )
    model = VisualGeoSemanticResidualFusion(model_config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    stored = SemanticGeoCacheDataset(paths["base_cache"])
    automatic = SemanticGeoCacheDataset(paths["autogeo_cache"])
    _assert_aligned(stored, automatic)
    prototypes = stored.text_prototypes.to(device)
    batch_size = int(evaluation.get("batch_size", 256))
    num_workers = int(evaluation.get("num_workers", 4))
    seed = int(evaluation.get("seed", 42))
    temperature = float(values.get("temperature", 0.1))
    datasets = {"no_geo": stored, "stored_geo": stored, condition_name: automatic, "perturbed_geo": stored}
    metrics, artifacts = {}, {}
    for condition, dataset in datasets.items():
        metrics[condition], artifacts[condition] = evaluate_condition(
            model, dataset, prototypes, stored.hierarchy_maps, device,
            condition=condition, batch_size=batch_size, num_workers=num_workers,
            temperature=temperature, seed=seed,
        )
    visual_error = max(float((artifacts["stored_geo"]["visual_logits"] - value["visual_logits"]).abs().max()) for value in artifacts.values())
    if visual_error != 0.0:
        raise RuntimeError(f"Visual-only logits changed across Geo conditions: {visual_error}")
    comparisons = {
        f"stored_geo_vs_{condition_name}": compare_outputs(artifacts["stored_geo"], artifacts[condition_name]),
        "stored_geo_vs_no_geo": compare_outputs(artifacts["stored_geo"], artifacts["no_geo"]),
        "stored_geo_vs_perturbed_geo": compare_outputs(artifacts["stored_geo"], artifacts["perturbed_geo"]),
    }
    recoveries = {}
    for metric in ("species_top1", "species_top5"):
        denominator = metrics["stored_geo"][metric] - metrics["no_geo"][metric]
        recoveries[metric] = None if abs(denominator) < 1e-8 else (
            metrics[condition_name][metric] - metrics["no_geo"][metric]
        ) / denominator
    valid_ratio = float(automatic.data["geo_mask"].float().mean())
    valid_fields = automatic.data["geo_mask"].any(0).nonzero().flatten().tolist()
    result = {
        "checkpoint": str(checkpoint_path), "checkpoint_sha256": _sha256(checkpoint_path),
        "stored_cache": paths["base_cache"], "autogeo_cache": paths["autogeo_cache"],
        "automatic_condition": condition_name,
        "automatic_geo_valid_ratio": valid_ratio,
        "automatic_valid_field_indices": valid_fields,
        "conditions": metrics, "pairwise": comparisons, "recovery": recoveries,
        "visual_logits_max_abs_error_across_conditions": visual_error,
        "seed": seed, "config_fingerprint": config["config_fingerprint"],
        "contract": {"frozen_model": True, "identical_visual_features": True,
                     "deterministic_global_perturbation": True,
                     "stored_geo_never_used_as_autogeo_provider": True},
    }
    output = Path(paths["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    atomic_json_write(output / "metrics.json", result)
    artifact_payload = {
        condition: {
            "top1": values["fused_logits"].argmax(1),
            "top5": values["fused_logits"].topk(min(5, values["fused_logits"].size(1)), 1).indices,
            "fused_logits": values["fused_logits"].half(),
            "fused_features": values["fused_features"].half(),
            "geo_acceptance": values["gates"].float(),
        } for condition, values in artifacts.items()
    }
    predictions = output / "predictions.pt"
    temporary_predictions = predictions.with_name(f".{predictions.name}.tmp")
    torch.save(artifact_payload, temporary_predictions)
    temporary_predictions.replace(predictions)
    lines = [f"# US-50 {condition_name} frozen-checkpoint ablation", "",
             f"- Automatic Geo valid ratio: `{valid_ratio:.4f}` ({len(valid_fields)}/27 fields available in at least one sample)"]
    for name, condition in metrics.items():
        retrieval = condition["retrieval"]
        lines.append(f"- {name}: Species R@1/R@5 `{retrieval['species']['top1']:.2f}/{retrieval['species']['top5']:.2f}`; "
                     f"Family `{retrieval['family']['top1']:.2f}/{retrieval['family']['top5']:.2f}`; "
                     f"Genus `{retrieval['genus']['top1']:.2f}/{retrieval['genus']['top5']:.2f}`; "
                     f"Level0 `{retrieval['level0']['top1']:.2f}/{retrieval['level0']['top5']:.2f}`")
    lines.append(f"- Species R@1/R@5 recovery: `{recoveries['species_top1']}` / `{recoveries['species_top5']}`")
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
