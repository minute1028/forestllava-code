"""GeoTIFF indexing, WGS84 center extraction and multimodal alignment."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import rasterio
from rasterio.warp import transform


@dataclass(frozen=True)
class GeoTiffCenter:
    sample_id: str
    path: str
    crs: str
    longitude: float
    latitude: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def build_image_index(root: Path) -> dict[str, Path]:
    if not root.is_dir():
        raise RuntimeError(f"Image directory does not exist: {root}")
    output: dict[str, Path] = {}
    for path in root.rglob("*.tif"):
        sample_id = path.name.split("_", 1)[0].strip()
        if not sample_id:
            continue
        if sample_id in output:
            raise RuntimeError(f"Duplicate GeoTIFF ID in {root}: {sample_id}")
        output[sample_id] = path
    return output


def read_center(sample_id: str, path: Path) -> GeoTiffCenter:
    with rasterio.open(path) as dataset:
        if dataset.crs is None:
            raise RuntimeError(f"GeoTIFF has no CRS: {path}")
        x = 0.5 * (dataset.bounds.left + dataset.bounds.right)
        y = 0.5 * (dataset.bounds.bottom + dataset.bounds.top)
        crs = str(dataset.crs)
        longitude, latitude = transform(dataset.crs, "EPSG:4326", [x], [y])
    longitude, latitude = float(longitude[0]), float(latitude[0])
    if not (-180 <= longitude <= 180 and -90 <= latitude <= 90):
        raise RuntimeError(f"Invalid WGS84 center for {path}: {longitude}, {latitude}")
    return GeoTiffCenter(sample_id, str(path), crs, longitude, latitude)


def distance_m(first: GeoTiffCenter, second: GeoTiffCenter) -> float:
    lon1, lat1 = map(math.radians, (first.longitude, first.latitude))
    lon2, lat2 = map(math.radians, (second.longitude, second.latitude))
    dlon, dlat = lon2 - lon1, lat2 - lat1
    value = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * 6_371_000.0 * math.asin(min(1.0, math.sqrt(value)))


def aligned_centers(
    sample_id: str,
    indices: dict[str, dict[str, Path]],
    max_delta_m: float,
) -> tuple[GeoTiffCenter, dict[str, GeoTiffCenter], float]:
    centers: dict[str, GeoTiffCenter] = {}
    for modality, index in indices.items():
        path = index.get(sample_id)
        if path is None:
            raise RuntimeError(f"Missing {modality} GeoTIFF for {sample_id}")
        centers[modality] = read_center(sample_id, path)
    anchor = centers["optical"]
    maximum = max((distance_m(anchor, center) for center in centers.values()), default=0.0)
    if maximum > max_delta_m:
        raise RuntimeError(
            f"Multimodal center mismatch for {sample_id}: {maximum:.3f} m > {max_delta_m:.3f} m"
        )
    return anchor, centers, maximum
