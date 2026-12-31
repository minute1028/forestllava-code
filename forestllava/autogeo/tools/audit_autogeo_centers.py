"""Audit and persist aligned Optical/MSI/SAR GeoTIFF centers for AutoGeo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from forestllava.autogeo.config import load_config
from forestllava.autogeo.geotiff import aligned_centers, build_image_index
from forestllava.autogeo.schema import atomic_json_write


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    paths, protocol = config["paths"], config["protocol"]
    sample_ids = list(map(str, torch.load(
        paths["base_cache"], map_location="cpu", weights_only=False
    )["sample_ids"]))
    expected = int(protocol.get("expected_samples", len(sample_ids)))
    if len(sample_ids) != expected:
        raise RuntimeError(f"AutoGeo sample count mismatch: {len(sample_ids)} != {expected}")
    indices = {
        "optical": build_image_index(Path(paths["optical_dir"])),
        "msi": build_image_index(Path(paths["msi_dir"])),
        "sar": build_image_index(Path(paths["sar_dir"])),
    }
    rows, deltas = [], []
    for sample_id in sample_ids:
        anchor, centers, delta = aligned_centers(
            sample_id, indices, float(protocol.get("max_center_delta_m", 5.0))
        )
        rows.append({"sample_id": sample_id, "anchor": anchor.to_dict(),
                     "modalities": {key: value.to_dict() for key, value in centers.items()},
                     "maximum_delta_m": delta})
        deltas.append(delta)
    manifest = Path(paths["centers_manifest"])
    manifest.parent.mkdir(parents=True, exist_ok=True)
    temporary = manifest.with_name(f".{manifest.name}.tmp")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    temporary.replace(manifest)
    tensor = torch.tensor(deltas)
    audit = {
        "samples": len(rows), "manifest": str(manifest),
        "maximum_allowed_delta_m": float(protocol.get("max_center_delta_m", 5.0)),
        "center_delta_m": {"mean": float(tensor.mean()), "p95": float(tensor.quantile(0.95)),
                           "max": float(tensor.max())},
        "config_fingerprint": config["config_fingerprint"],
    }
    atomic_json_write(manifest.with_suffix(".audit.json"), audit)
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
