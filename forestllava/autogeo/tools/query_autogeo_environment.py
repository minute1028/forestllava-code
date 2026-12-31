"""Build resumable independent AutoGeo environment records from a configured provider."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

from forestllava.autogeo.config import load_config
from forestllava.autogeo.geotiff import build_image_index, read_center
from forestllava.autogeo.providers import build_provider
from forestllava.autogeo.schema import (
    ENV_FIELDS,
    atomic_json_write,
    config_fingerprint,
    safe_float,
    validate_environment_record,
)


def provider_preflight(config: dict) -> dict[str, object]:
    provider_type = config["provider"].get("type")
    result: dict[str, object] = {"provider_type": provider_type, "ready": False}
    if provider_type == "coordinate_only":
        return {**result, "ready": True, "status": "ready", "available_environment_fields": 0}
    if provider_type == "gee":
        try:
            import ee
        except ImportError:
            return {**result, "status": "provider_package_missing", "detail": "earthengine-api is not installed"}
        try:
            ee.Initialize(project=config["provider"].get("project")) if config["provider"].get("project") else ee.Initialize()
        except Exception as error:
            return {**result, "status": "provider_authentication_missing", "detail": str(error)}
        return {**result, "ready": True, "status": "ready"}
    if provider_type == "local_raster":
        fields = config["provider"].get("fields", {})
        missing = [spec.get("path") for spec in fields.values() if not Path(spec.get("path", "")).is_file()]
        ready = bool(fields) and not missing
        return {
            **result, "ready": ready,
            "status": "ready" if ready else ("local_rasters_missing" if fields else "local_rasters_unconfigured"),
            "available_environment_fields": len(fields), "missing": missing,
        }
    return {**result, "status": "unsupported_provider"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int)
    args = parser.parse_args()
    config = load_config(args.config)
    project = os.environ.get("EARTHENGINE_PROJECT")
    if project:
        config["provider"]["project"] = project
        config["config_fingerprint"] = config_fingerprint(
            {key: value for key, value in config.items() if key != "config_fingerprint"}
        )
    if args.preflight:
        report = provider_preflight(config)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        raise SystemExit(0 if report["ready"] else 4)

    provider = build_provider(config["provider"])
    paths, protocol = config["paths"], config["protocol"]
    base = torch.load(paths["base_cache"], map_location="cpu", weights_only=False)
    all_ids = list(map(str, base["sample_ids"]))
    end = len(all_ids) if args.end is None else min(args.end, len(all_ids))
    sample_ids = all_ids[args.start:end]
    images = build_image_index(Path(paths["optical_dir"]))
    output = Path(paths["environment_records"])
    output.mkdir(parents=True, exist_ok=True)
    existing, pending, failures = 0, [], []
    strict = bool(protocol.get("strict_sources", True))
    for sample_id in sample_ids:
        destination = output / f"{sample_id}.json"
        if destination.is_file():
            try:
                record = json.loads(destination.read_text(encoding="utf-8"))
                validate_environment_record(record, sample_id, strict_sources=strict,
                                            expected_provider=provider.name, expected_sources=provider.sources)
                existing += 1
                continue
            except Exception:
                pass
        path = images.get(sample_id)
        if path is None:
            failures.append({"sample_id": sample_id, "error": "missing Optical GeoTIFF"})
        else:
            pending.append(read_center(sample_id, path))

    batch_size = max(1, int(config["provider"].get("batch_size", 100)))
    retries = max(1, int(config["provider"].get("max_retries", 4)))
    delay = float(config["provider"].get("retry_base_seconds", 2.0))
    queried = 0
    for start in range(0, len(pending), batch_size):
        batch = pending[start:start + batch_size]
        for attempt in range(retries):
            try:
                records = provider.query_many(batch)
                if len(records) != len(batch):
                    raise RuntimeError(f"Provider returned {len(records)} records for {len(batch)} points")
                for center, record in zip(batch, records):
                    validate_environment_record(record, center.sample_id, strict_sources=strict,
                                                expected_provider=provider.name, expected_sources=provider.sources)
                    atomic_json_write(output / f"{center.sample_id}.json", record)
                    queried += 1
                break
            except Exception as error:
                if attempt + 1 == retries:
                    failures.extend({"sample_id": center.sample_id, "error": repr(error)} for center in batch)
                else:
                    time.sleep(delay * (2 ** attempt))
        print(f"AutoGeo provider progress: {min(start + len(batch), len(pending))}/{len(pending)}")

    valid_counts = {field: 0 for field in ENV_FIELDS}
    for sample_id in sample_ids:
        path = output / f"{sample_id}.json"
        if not path.is_file():
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        for field in ENV_FIELDS:
            valid_counts[field] += safe_float(record.get(field)) is not None
    available = existing + queried
    audit = {
        "requested": len(sample_ids), "existing": existing, "queried": queried,
        "available": available, "failed": len(failures), "failures": failures,
        "field_valid_count": valid_counts,
        "field_valid_ratio": {field: count / max(available, 1) for field, count in valid_counts.items()},
        "provider": provider.name, "sources": provider.sources,
        "schema_config_fingerprint": config["config_fingerprint"],
    }
    atomic_json_write(output / "provider_audit.json", audit)
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    if failures:
        raise RuntimeError(f"AutoGeo provider has {len(failures)} failed records; rerun to resume")


if __name__ == "__main__":
    main()
