"""Environment providers for Earth Engine and local raster deployments."""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Iterable

import rasterio
from rasterio.warp import transform

from .geotiff import GeoTiffCenter
from .schema import ENV_FIELDS, PROVIDER_SOURCES, SCHEMA_VERSION


class EnvironmentProvider(ABC):
    name: str
    sources: dict[str, str]

    @abstractmethod
    def query_many(self, centers: Iterable[GeoTiffCenter]) -> list[dict[str, Any]]:
        raise NotImplementedError


class CoordinateOnlyProvider(EnvironmentProvider):
    """Use only coordinates encoded in GeoTIFF metadata."""

    name = "coordinate_only"
    sources = {"coordinates": "geotiff_metadata"}

    def query_many(self, centers: Iterable[GeoTiffCenter]) -> list[dict[str, Any]]:
        output = []
        for center in centers:
            record = {field: None for field in ENV_FIELDS}
            record.update({
                "sample_id": center.sample_id,
                "longitude": center.longitude,
                "latitude": center.latitude,
                "schema_version": SCHEMA_VERSION,
                "provider": self.name,
                "sources": self.sources,
            })
            output.append(record)
        return output


class LocalRasterProvider(EnvironmentProvider):
    """Sample any configured subset of environment rasters without network access."""

    name = "local_raster"

    def __init__(self, fields: dict[str, dict[str, Any]]) -> None:
        unknown = set(fields) - set(ENV_FIELDS)
        if unknown:
            raise RuntimeError(f"Unknown local AutoGeo fields: {sorted(unknown)}")
        if not fields:
            raise RuntimeError("Local raster provider requires at least one environment field")
        self.fields = fields
        self.sources = {field: str(spec["path"]) for field, spec in fields.items()}

    def query_many(self, centers: Iterable[GeoTiffCenter]) -> list[dict[str, Any]]:
        centers = list(centers)
        sampled = {field: [None] * len(centers) for field in ENV_FIELDS}
        longitudes = [center.longitude for center in centers]
        latitudes = [center.latitude for center in centers]
        # Open each global raster once per provider batch instead of once per sample.
        with ExitStack() as stack:
            for field, spec in self.fields.items():
                path = Path(spec["path"])
                if not path.is_file():
                    raise RuntimeError(f"Configured AutoGeo raster is missing: {path}")
                dataset = stack.enter_context(rasterio.open(path))
                xs, ys = transform("EPSG:4326", dataset.crs, longitudes, latitudes)
                band = int(spec.get("band", 1))
                scale = float(spec.get("scale", 1.0))
                offset = float(spec.get("offset", 0.0))
                for index, sample in enumerate(dataset.sample(zip(xs, ys), indexes=band, masked=True)):
                    value = sample[0]
                    if bool(getattr(value, "mask", False)):
                        continue
                    value = float(value)
                    if dataset.nodata is not None and value == float(dataset.nodata):
                        continue
                    sampled[field][index] = value * scale + offset

        output = []
        for index, center in enumerate(centers):
            record = {field: sampled[field][index] for field in ENV_FIELDS}
            record.update({
                "sample_id": center.sample_id,
                "longitude": center.longitude,
                "latitude": center.latitude,
                "schema_version": SCHEMA_VERSION,
                "provider": self.name,
                "sources": self.sources,
            })
            output.append(record)
        return output


class EarthEngineProvider(EnvironmentProvider):
    """Batch-query the original SRTM, SoilGrids and WorldClim sources."""

    name = "google_earth_engine"

    def __init__(self, project: str | None = None, batch_size: int = 200) -> None:
        try:
            import ee
        except ImportError as error:
            raise RuntimeError("earthengine-api is required for the GEE AutoGeo provider") from error
        self.ee = ee
        ee.Initialize(project=project) if project else ee.Initialize()
        self.batch_size = max(1, int(batch_size))
        self.sources = dict(PROVIDER_SOURCES)
        self.terrain = ee.Terrain.products(ee.Image(PROVIDER_SOURCES["terrain"])).select(
            ["elevation", "slope", "aspect"]
        )
        soil_bands = ["wv0033_0-5cm", "wv0033_5-15cm", "wv0033_15-30cm"]
        self.soil = ee.ImageCollection(PROVIDER_SOURCES["soil"]).first().select(soil_bands).rename(
            ["soil_moisture_0_5cm", "soil_moisture_5_15cm", "soil_moisture_15_30cm"]
        )
        self.climate = ee.Image(PROVIDER_SOURCES["bioclimate"]).select(
            [f"bio{i:02d}" for i in range(1, 20)]
        )

    def _sample_image(self, image: Any, features: Any, scale: float) -> dict[str, dict[str, Any]]:
        sampled = image.sampleRegions(
            collection=features, scale=scale, geometries=False, tileScale=4
        ).getInfo()
        return {
            str(item["properties"]["sample_id"]): item["properties"]
            for item in sampled.get("features", [])
        }

    def _query_batch(self, centers: list[GeoTiffCenter]) -> list[dict[str, Any]]:
        ee = self.ee
        features = [
            ee.Feature(ee.Geometry.Point([center.longitude, center.latitude]), {"sample_id": center.sample_id})
            for center in centers
        ]
        collection = ee.FeatureCollection(features)
        # Keep the original provider resolutions; a shared 30 m request would
        # silently resample SoilGrids and WorldClim and change the protocol.
        terrain = self._sample_image(self.terrain, collection, 30.0)
        soil = self._sample_image(self.soil, collection, 250.0)
        climate = self._sample_image(self.climate, collection, 927.67)
        output = []
        for center in centers:
            properties = {
                **terrain.get(center.sample_id, {}),
                **soil.get(center.sample_id, {}),
                **climate.get(center.sample_id, {}),
            }
            record = {field: properties.get(field) for field in ENV_FIELDS}
            record.update({
                "sample_id": center.sample_id,
                "longitude": center.longitude,
                "latitude": center.latitude,
                "schema_version": SCHEMA_VERSION,
                "provider": self.name,
                "sources": self.sources,
            })
            output.append(record)
        return output

    def query_many(self, centers: Iterable[GeoTiffCenter]) -> list[dict[str, Any]]:
        centers = list(centers)
        output = []
        for start in range(0, len(centers), self.batch_size):
            output.extend(self._query_batch(centers[start:start + self.batch_size]))
        return output


def build_provider(config: dict[str, Any]) -> EnvironmentProvider:
    provider_type = config.get("type")
    if provider_type == "coordinate_only":
        return CoordinateOnlyProvider()
    if provider_type == "gee":
        return EarthEngineProvider(config.get("project"), config.get("batch_size", 200))
    if provider_type == "local_raster":
        return LocalRasterProvider(config.get("fields", {}))
    raise RuntimeError(f"Unsupported AutoGeo provider type: {provider_type}")
