"""Stable AutoGeo field and provider contracts."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping


SCHEMA_VERSION = "forestllava-autogeo-v1"
GEO_FIELDS = [
    "longitude", "latitude", "elevation", "slope", "aspect",
    "soil_moisture_0_5cm", "soil_moisture_5_15cm", "soil_moisture_15_30cm",
] + [f"bio{i:02d}" for i in range(1, 20)]
ENV_FIELDS = GEO_FIELDS[2:]
PROVIDER_SOURCES = {
    "terrain": "USGS/SRTMGL1_003",
    "soil": "ISRIC/SoilGrids250m/v20",
    "bioclimate": "WORLDCLIM/V1/BIO",
}


def safe_float(value: Any) -> float | None:
    if value in (None, "", "None"):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def config_fingerprint(data: Mapping[str, Any]) -> str:
    encoded = json.dumps(data, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def atomic_json_write(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def validate_environment_record(
    record: Mapping[str, Any], sample_id: str, *, strict_sources: bool = True,
    expected_provider: str | None = None,
    expected_sources: Mapping[str, str] | None = None,
) -> tuple[list[float], list[bool]]:
    if str(record.get("sample_id")) != str(sample_id):
        raise RuntimeError(f"AutoGeo record ID mismatch for {sample_id}")
    if record.get("schema_version") != SCHEMA_VERSION:
        raise RuntimeError(f"Unsupported AutoGeo schema for {sample_id}")
    if expected_provider is not None and record.get("provider") != expected_provider:
        raise RuntimeError(f"AutoGeo provider contract mismatch for {sample_id}")
    source_contract = dict(expected_sources or PROVIDER_SOURCES)
    if strict_sources and record.get("sources") != source_contract:
        raise RuntimeError(f"AutoGeo source contract mismatch for {sample_id}")
    values = [safe_float(record.get(field)) for field in ENV_FIELDS]
    return [0.0 if value is None else value for value in values], [value is not None for value in values]
