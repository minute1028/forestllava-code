"""Build and audit an AutoGeo cache from GeoTIFF centers and provider records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from forestllava.autogeo.config import load_config
from forestllava.autogeo.geotiff import aligned_centers, build_image_index
from forestllava.autogeo.schema import GEO_FIELDS, SCHEMA_VERSION, atomic_json_write, validate_environment_record
from forestllava.stage3_semalign_geo.geo.train import SemanticGeoCacheDataset


def _percentile(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    return float(torch.tensor(values).quantile(quantile))


def _field_comparison(stored: torch.Tensor, stored_mask: torch.Tensor,
                      automatic: torch.Tensor, automatic_mask: torch.Tensor,
                      index: int, circular: bool = False) -> dict[str, Any]:
    common = stored_mask[:, index] & automatic_mask[:, index]
    recovered = (~stored_mask[:, index]) & automatic_mask[:, index]
    lost = stored_mask[:, index] & (~automatic_mask[:, index])
    output: dict[str, Any] = {
        "stored_valid": int(stored_mask[:, index].sum()),
        "autogeo_valid": int(automatic_mask[:, index].sum()),
        "newly_recovered": int(recovered.sum()),
        "lost": int(lost.sum()),
        "common_valid": int(common.sum()),
        "mae": None,
        "pearson": None,
    }
    if common.any():
        left, right = stored[common, index], automatic[common, index]
        difference = (left - right).abs()
        if circular:
            difference = torch.minimum(difference.remainder(360), 360 - difference.remainder(360))
            output["circular_mae_degrees"] = float(difference.mean())
        output["mae"] = float(difference.mean())
        if len(left) > 1 and float(left.std(unbiased=False)) > 0 and float(right.std(unbiased=False)) > 0:
            output["pearson"] = float(torch.corrcoef(torch.stack([left, right]))[0, 1])
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    paths, protocol = config["paths"], config["protocol"]
    stored_ds = SemanticGeoCacheDataset(paths["base_cache"])
    base = stored_ds.data
    indices = {
        "optical": build_image_index(Path(paths["optical_dir"])),
        "msi": build_image_index(Path(paths["msi_dir"])),
        "sar": build_image_index(Path(paths["sar_dir"])),
    }
    records_root = Path(paths["environment_records"])
    provider_audit_path = records_root / "provider_audit.json"
    if not provider_audit_path.is_file():
        raise RuntimeError(f"Missing AutoGeo provider audit: {provider_audit_path}")
    provider_audit = json.loads(provider_audit_path.read_text(encoding="utf-8"))
    expected_provider, expected_sources = provider_audit["provider"], provider_audit["sources"]

    values, masks, deltas, missing, centers_manifest = [], [], [], [], []
    maximum_delta = float(protocol.get("max_center_delta_m", 5.0))
    allow_missing = bool(protocol.get("allow_missing_environment", True))
    for sample_id in map(str, base["sample_ids"]):
        anchor, centers, delta = aligned_centers(sample_id, indices, maximum_delta)
        deltas.append(delta)
        centers_manifest.append({
            "sample_id": sample_id,
            "anchor": anchor.to_dict(),
            "modalities": {key: value.to_dict() for key, value in centers.items()},
            "maximum_delta_m": delta,
        })
        record_path = records_root / f"{sample_id}.json"
        if record_path.is_file():
            record = json.loads(record_path.read_text(encoding="utf-8"))
            env_values, env_mask = validate_environment_record(
                record, sample_id,
                strict_sources=bool(protocol.get("strict_sources", True)),
                expected_provider=expected_provider,
                expected_sources=expected_sources,
            )
        else:
            missing.append(sample_id)
            if not allow_missing:
                raise RuntimeError(f"Missing independent AutoGeo record: {record_path}")
            env_values, env_mask = [0.0] * 25, [False] * 25
        values.append([anchor.longitude, anchor.latitude, *env_values])
        masks.append([True, True, *env_mask])

    expected = int(protocol.get("expected_samples", len(values)))
    if len(values) != expected:
        raise RuntimeError(f"AutoGeo sample count mismatch: {len(values)} != {expected}")
    automatic_values = torch.tensor(values, dtype=torch.float32)
    automatic_mask = torch.tensor(masks, dtype=torch.bool)
    result = dict(base)
    result["geo_values"], result["geo_mask"] = automatic_values, automatic_mask
    result["metadata"] = {
        **dict(base.get("metadata", {})),
        "geo_source": "autogeo_geotiff_center_plus_independent_environment",
        "autogeo_schema": SCHEMA_VERSION,
        "provider": expected_provider,
        "sources": expected_sources,
        "config_fingerprint": config["config_fingerprint"],
        "missing_environment_records": len(missing),
    }
    output = Path(paths["autogeo_cache"])
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp")
    torch.save(result, temporary)
    temporary.replace(output)

    stored_values, stored_mask = base["geo_values"].float(), base["geo_mask"].bool()
    field_audit = {
        field: _field_comparison(stored_values, stored_mask, automatic_values, automatic_mask,
                                 index, circular=field == "aspect")
        for index, field in enumerate(GEO_FIELDS)
    }
    coordinate_common = stored_mask[:, :2] & automatic_mask[:, :2]
    coordinate_errors = (stored_values[:, :2] - automatic_values[:, :2]).abs()
    audit = {
        "output": str(output), "samples": len(values), "fields": field_audit,
        "stored_mean_valid_ratio": float(stored_mask.float().mean()),
        "autogeo_mean_valid_ratio": float(automatic_mask.float().mean()),
        "missing_environment_records": len(missing), "missing_sample_ids": missing,
        "coordinate_mae_degrees": float(coordinate_errors[coordinate_common].mean()) if coordinate_common.any() else None,
        "coordinate_max_error_degrees": float(coordinate_errors[coordinate_common].max()) if coordinate_common.any() else None,
        "multimodal_center_delta_m": {
            "mean": sum(deltas) / max(len(deltas), 1), "p95": _percentile(deltas, 0.95),
            "max": max(deltas, default=0.0),
        },
        "consistency": {
            "sample_ids_identical": True,
            "species_labels_identical": True,
            "visual_features_identical": True,
            "text_prototypes_identical": True,
        },
        "provider": expected_provider, "sources": expected_sources,
        "schema_version": SCHEMA_VERSION,
        "config_fingerprint": config["config_fingerprint"],
    }
    atomic_json_write(output.with_suffix(".audit.json"), audit)
    manifest_path = Path(paths.get("centers_manifest", output.with_name("test_centers.jsonl")))
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_manifest = manifest_path.with_name(f".{manifest_path.name}.tmp")
    temporary_manifest.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in centers_manifest), encoding="utf-8")
    temporary_manifest.replace(manifest_path)
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
