"""Join frozen SemAlign feature exports with 27-field Geo data by sample ID."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Mapping, Optional

import torch

from forest_clip.data.forest_tif_dataset import DEFAULT_AUX_FIELDS, _read_json  # noqa: E402


def _safe_float(value: object) -> Optional[float]:
    if value in (None, "", "None"):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def read_manifest(csv_path: str) -> list[Dict[str, str]]:
    with open(csv_path, newline="", encoding="utf-8-sig") as handle:
        rows = [dict(row) for row in csv.DictReader(handle)]
    return [row for row in rows if str(row.get("sample_id", "")).strip() and str(row.get("is_valid", "true")).lower() in {"true", ""}]


def build_class_mappings(train_csv: str, expected_species: int) -> Dict[str, Dict[str, int]]:
    columns = {"level0": "level0", "family": "level1_family", "genus": "level2_genus", "species": "level3_species"}
    mappings: Dict[str, Dict[str, int]] = {level: {} for level in columns}
    for row in read_manifest(train_csv):
        for level, column in columns.items():
            value = str(row.get(column, "")).strip()
            if value and value not in mappings[level]:
                mappings[level][value] = len(mappings[level])
    if len(mappings["species"]) != expected_species:
        raise RuntimeError(
            f"Expected {expected_species} species from train manifest, got {len(mappings['species'])}"
        )
    return mappings


def build_hierarchy_maps(train_csv: str, mappings: Mapping[str, Mapping[str, int]]) -> Dict[str, torch.Tensor]:
    output = {
        "species_to_genus": torch.full((len(mappings["species"]),), -1, dtype=torch.long),
        "species_to_family": torch.full((len(mappings["species"]),), -1, dtype=torch.long),
        "species_to_level0": torch.full((len(mappings["species"]),), -1, dtype=torch.long),
    }
    for row in read_manifest(train_csv):
        species = str(row.get("level3_species", "")).strip()
        if species not in mappings["species"]:
            continue
        index = mappings["species"][species]
        output["species_to_genus"][index] = mappings["genus"][str(row.get("level2_genus", "")).strip()]
        output["species_to_family"][index] = mappings["family"][str(row.get("level1_family", "")).strip()]
        output["species_to_level0"][index] = mappings["level0"][str(row.get("level0", "")).strip()]
    if any((value < 0).any() for value in output.values()):
        raise RuntimeError("Incomplete species hierarchy map")
    return output


def mappings_from_export_labels(
    export: Mapping[str, object],
    split_rows: list[Dict[str, str]],
    train_csv: str,
    expected_species: int,
) -> Optional[Dict[str, Dict[str, int]]]:
    """Recover the prototype class order from labels saved by SemAlign export."""
    labels = export.get("species_labels")
    if not isinstance(labels, torch.Tensor):
        return None
    ids = list(map(str, export["sample_ids"]))
    if labels.shape != (len(ids),):
        raise RuntimeError("Export species_labels must match sample_ids")
    row_by_id = {str(row["sample_id"]).strip(): row for row in split_rows}
    species_to_index: Dict[str, int] = {}
    index_to_species: Dict[int, str] = {}
    for sample_id, label in zip(ids, labels.tolist()):
        row = row_by_id.get(sample_id)
        if row is None:
            raise RuntimeError(f"Export label ID is absent from split manifest: {sample_id}")
        species = str(row.get("level3_species", "")).strip()
        index = int(label)
        if species in species_to_index and species_to_index[species] != index:
            raise RuntimeError(f"Species {species} has conflicting export indices")
        if index in index_to_species and index_to_species[index] != species:
            raise RuntimeError(f"Export index {index} maps to multiple species")
        species_to_index[species] = index
        index_to_species[index] = species
    expected = set(range(expected_species))
    if set(index_to_species) != expected or len(species_to_index) != expected_species:
        raise RuntimeError(
            f"Export labels do not define one complete {expected_species}-species prototype order"
        )

    base = build_class_mappings(train_csv, expected_species)
    base["species"] = species_to_index
    return base


def load_feature_export(path: str, expected_species: int) -> Mapping[str, object]:
    data = torch.load(path, map_location="cpu", weights_only=False)
    required = {"sample_ids", "visual_features", "text_prototypes", "metadata"}
    if not isinstance(data, Mapping) or required - set(data):
        raise RuntimeError(f"Feature export must contain {sorted(required)}")
    ids = list(map(str, data["sample_ids"]))
    features = data["visual_features"]
    prototypes = data["text_prototypes"]
    if len(ids) != len(set(ids)) or not isinstance(features, torch.Tensor) or features.shape != (len(ids), 512):
        raise RuntimeError("Feature export needs unique sample_ids and visual_features [N, 512]")
    if not isinstance(prototypes, torch.Tensor) or prototypes.shape != (expected_species, 512):
        raise RuntimeError(
            f"Feature export text_prototypes must be [{expected_species}, 512]"
        )
    metadata = data["metadata"]
    if not isinstance(metadata, Mapping) or not metadata.get("visual_source") or not metadata.get("text_space_id"):
        raise RuntimeError("metadata must declare visual_source and text_space_id")
    if metadata.get("image_side_geo") is not False:
        raise RuntimeError("Refusing feature export unless metadata.image_side_geo is explicitly false")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature_export", required=True)
    parser.add_argument("--split_csv", required=True)
    parser.add_argument("--train_csv", required=True)
    parser.add_argument("--label_root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--expected_samples", type=int, required=True)
    parser.add_argument("--expected_species", type=int, default=50)
    parser.add_argument(
        "--join_policy",
        choices=["strict", "audited_intersection"],
        default="strict",
        help=(
            "strict requires complete manifest coverage; audited_intersection allows an exported "
            "training subset but rejects export IDs outside the manifest and records every omitted ID"
        ),
    )
    args = parser.parse_args()

    export = load_feature_export(args.feature_export, args.expected_species)
    rows = read_manifest(args.split_csv)
    feature_by_id = {
        str(sample_id): export["visual_features"][idx].float()
        for idx, sample_id in enumerate(export["sample_ids"])
    }
    class_mappings = mappings_from_export_labels(
        export, rows, args.train_csv, args.expected_species
    )
    label_source = "semantic_export" if class_mappings is not None else "train_manifest"
    class_mappings = class_mappings or build_class_mappings(
        args.train_csv, args.expected_species
    )
    species_mapping = class_mappings["species"]
    sample_ids, visual, geo_values, geo_masks, labels = [], [], [], [], []
    manifest_ids = {str(row["sample_id"]).strip() for row in rows}
    export_ids = set(feature_by_id)
    extra_export_ids = sorted(export_ids - manifest_ids)
    missing_export_ids = sorted(manifest_ids - export_ids)
    if extra_export_ids:
        raise RuntimeError(
            f"Feature export contains {len(extra_export_ids)} IDs outside the split manifest; "
            f"first IDs={extra_export_ids[:10]}"
        )
    joined_rows = [row for row in rows if str(row["sample_id"]).strip() in export_ids]
    expected_samples = len(export_ids) if args.expected_samples <= 0 else args.expected_samples
    if len(joined_rows) != expected_samples:
        raise RuntimeError(
            f"Strict feature/manifest join contains {len(joined_rows)} rows, "
            f"expected {expected_samples} (raw manifest={len(rows)}, export={len(feature_by_id)})"
        )
    if len(joined_rows) != len(feature_by_id):
        raise RuntimeError(
            f"Feature export/manifest ID mismatch: joined={len(joined_rows)} export={len(feature_by_id)}"
        )
    for row in joined_rows:
        sample_id = str(row["sample_id"]).strip()
        if sample_id not in feature_by_id:
            raise RuntimeError(f"Feature export misses manifest sample ID {sample_id}")
        auxiliary_path = Path(args.label_root) / f"{sample_id}.auxiliary.json"
        if not auxiliary_path.exists():
            raise RuntimeError(f"Missing auxiliary file: {auxiliary_path}")
        auxiliary = _read_json(str(auxiliary_path))
        values, mask = [], []
        for field in DEFAULT_AUX_FIELDS:
            value = _safe_float(auxiliary.get(field))
            if value is None and field in {"longitude", "latitude"}:
                value = _safe_float(row.get(field))
            values.append(0.0 if value is None else value)
            mask.append(value is not None)
        species = str(row.get("level3_species", "")).strip()
        if species not in species_mapping:
            raise RuntimeError(f"Unknown species in split: {species}")
        sample_ids.append(sample_id)
        visual.append(feature_by_id[sample_id])
        geo_values.append(values)
        geo_masks.append(mask)
        labels.append(species_mapping[species])

    if isinstance(export.get("species_labels"), torch.Tensor):
        export_label_by_id = {
            str(sample_id): int(export["species_labels"][idx])
            for idx, sample_id in enumerate(export["sample_ids"])
        }
        mismatches = [
            sample_id for sample_id, label in zip(sample_ids, labels)
            if export_label_by_id[sample_id] != label
        ]
        if mismatches:
            raise RuntimeError(
                f"Geo cache labels differ from SemAlign prototype order for {len(mismatches)} samples"
            )

    result = {
        "sample_ids": sample_ids,
        "visual_features": torch.stack(visual),
        "geo_values": torch.tensor(geo_values, dtype=torch.float32),
        "geo_mask": torch.tensor(geo_masks, dtype=torch.bool),
        "species_labels": torch.tensor(labels, dtype=torch.long),
        "text_prototypes": torch.nn.functional.normalize(export["text_prototypes"].float(), dim=-1),
        "hierarchy_maps": build_hierarchy_maps(args.train_csv, class_mappings),
        "metadata": {
            **dict(export["metadata"]),
            "split_csv": args.split_csv,
            "sample_count": len(sample_ids),
            "geo_fields": list(DEFAULT_AUX_FIELDS),
            "class_mappings": class_mappings,
            "join_policy": args.join_policy,
            "raw_manifest_samples": len(rows),
            "export_samples": len(export_ids),
            "omitted_manifest_samples": len(missing_export_ids),
            "label_source": label_source,
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, output)
    audit = {
        "output": str(output),
        "samples": len(sample_ids),
        "visual_source": result["metadata"]["visual_source"],
        "text_space_id": result["metadata"]["text_space_id"],
        "image_side_geo": result["metadata"]["image_side_geo"],
        "geo_valid_ratio": float(result["geo_mask"].float().mean()),
        "join_policy": args.join_policy,
        "raw_manifest_samples": len(rows),
        "export_samples": len(export_ids),
        "omitted_manifest_samples": len(missing_export_ids),
        "label_source": label_source,
        "omitted_manifest_ids": missing_export_ids,
    }
    output.with_suffix(".json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
