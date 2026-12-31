"""Prepare available WorldClim rasters for offline AutoGeo."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import rasterio

from forestllava.autogeo.schema import atomic_json_write


BASE_URL = "https://geodata.ucdavis.edu/climate/worldclim/2_1/base"


def _download(url: str, destination: Path) -> None:
    if destination.is_file() and destination.stat().st_size > 0:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    existing = temporary.stat().st_size if temporary.is_file() else 0
    headers = {"User-Agent": "Forest-LLaVA-AutoGeo/1.0"}
    if existing:
        headers["Range"] = f"bytes={existing}-"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=120) as response:
        resumed = existing > 0 and getattr(response, "status", None) == 206
        mode = "ab" if resumed else "wb"
        if existing and not resumed:
            existing = 0
        with temporary.open(mode) as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
    temporary.replace(destination)


def _extract(archive: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(output)


def _derive_terrain(elevation_path: Path, output: Path) -> None:
    with rasterio.open(elevation_path) as source:
        elevation = source.read(1, masked=True).astype(np.float32)
        profile = source.profile.copy()
        latitude = np.deg2rad(source.xy(np.arange(source.height), np.zeros(source.height))[1])
        y_spacing = abs(source.transform.e) * 111_320.0
        x_spacing = abs(source.transform.a) * 111_320.0 * np.maximum(np.cos(latitude), 1e-6)
        filled = elevation.filled(np.nan)
        dz_dy = np.gradient(filled, axis=0) / y_spacing
        dz_dx = np.gradient(filled, axis=1) / x_spacing[:, None]
        slope = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))
        aspect = (np.degrees(np.arctan2(-dz_dx, dz_dy)) + 360.0) % 360.0
        mask = np.ma.getmaskarray(elevation) | ~np.isfinite(slope) | ~np.isfinite(aspect)
        profile.update(dtype="float32", nodata=-9999.0, compress="deflate")
        for name, values in (("elevation", filled), ("slope", slope), ("aspect", aspect)):
            path = output / f"{name}.tif"
            with rasterio.open(path, "w", **profile) as destination:
                destination.write(np.where(mask, -9999.0, values).astype(np.float32), 1)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/autogeo/rasters/worldclim_2_1_2.5m")
    parser.add_argument("--resolution", default="2.5m", choices=("30s", "2.5m", "5m", "10m"))
    parser.add_argument("--archives-only", action="store_true",
                        help="Never access the network; require uploaded archives.")
    parser.add_argument(
        "--require-elevation", action="store_true",
        help="Require elevation and derive terrain fields instead of preparing BIO-only data.",
    )
    args = parser.parse_args()
    output = Path(args.output)
    downloads = output / "downloads"
    bio_archive = downloads / f"wc2.1_{args.resolution}_bio.zip"
    elev_archive = downloads / f"wc2.1_{args.resolution}_elev.zip"
    bio_rasters = [output / f"wc2.1_{args.resolution}_bio_{index}.tif" for index in range(1, 20)]
    elevation_raster = output / f"wc2.1_{args.resolution}_elev.tif"
    required_archives = []
    if not all(path.is_file() for path in bio_rasters):
        required_archives.append(bio_archive)
    if args.require_elevation and not elevation_raster.is_file():
        required_archives.append(elev_archive)
    if args.archives_only:
        missing_archives = [str(path) for path in required_archives if not path.is_file()]
        if missing_archives:
            raise RuntimeError(f"Uploaded WorldClim archives are missing: {missing_archives}")
    else:
        _download(f"{BASE_URL}/{bio_archive.name}", bio_archive)
        if args.require_elevation:
            _download(f"{BASE_URL}/{elev_archive.name}", elev_archive)
    if bio_archive.is_file():
        _extract(bio_archive, output)
    required = bio_rasters
    available_fields = [f"bio{index:02d}" for index in range(1, 20)]
    missing_fields = [
        "elevation", "slope", "aspect",
        "soil_moisture_0_5cm", "soil_moisture_5_15cm", "soil_moisture_15_30cm",
    ]
    if args.require_elevation:
        if elev_archive.is_file():
            _extract(elev_archive, output)
        source_elevation = elevation_raster
        if not source_elevation.is_file():
            raise RuntimeError(f"WorldClim elevation archive misses {source_elevation.name}")
        _derive_terrain(source_elevation, output)
        required += [output / name for name in ("elevation.tif", "slope.tif", "aspect.tif")]
        available_fields = ["elevation", "slope", "aspect", *available_fields]
        missing_fields = missing_fields[3:]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(f"Offline AutoGeo preparation misses rasters: {missing}")
    audit = {
        "status": "ready", "provider": "WorldClim 2.1",
        "resolution": args.resolution,
        "available_environment_fields": len(available_fields),
        "available_geo_fields_including_coordinates": len(available_fields) + 2,
        "available_fields": available_fields,
        "missing_geo_fields": missing_fields,
        "scaled_to_training_contract": {
            "factor": 10.0,
            "fields": ["bio01", "bio02", "bio04", "bio05", "bio06", "bio07", "bio08", "bio09", "bio10", "bio11"],
        },
        "files": {path.name: {"bytes": path.stat().st_size, "sha256": _sha256(path)} for path in required},
    }
    atomic_json_write(output / "PREPARE_AUDIT.json", audit)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
