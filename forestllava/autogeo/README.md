# AutoGeo: environment acquisition and frozen-checkpoint ablation

AutoGeo is an optional spatial-prior evaluation path for Forest-LLaVA. It derives independent environmental attributes at each georeferenced sample location, builds an AutoGeo test cache that retains the stored cache's visual features, labels and text prototypes, and evaluates a frozen Stage-3 checkpoint under several Geo-input conditions. It does not retrain the backbone or replace the released Stage-3 weights. Stage-1 to Stage-4 training and the released main evaluation are unchanged.

The package is self-contained under `forestllava.autogeo`; the ablation calls the existing public `forestllava.stage3_semalign_geo.geo` model and metric code.

## Package layout

| Path | Responsibility |
|---|---|
| `schema.py` | Stable 27-field ordering, provider source contracts, schema version and strict record validation |
| `config.py` | YAML loading, required sections and config fingerprint |
| `geotiff.py` | GeoTIFF image indexing, CRS-checked center extraction in WGS84, Optical/MSI/SAR alignment audit |
| `providers.py` | `coordinate_only`, offline `local_raster` and optional Earth Engine providers |
| `evaluation.py` | Frozen-checkpoint evaluation and deterministic condition comparison |
| `tools/prepare_autogeo_worldclim.py` | Download or unpack WorldClim 2.1 rasters and derive elevation, slope and aspect |
| `tools/query_autogeo_environment.py` | Resumable per-sample environment queries and provider audit |
| `tools/audit_autogeo_centers.py` | Alignment audit before cache construction |
| `tools/build_autogeo_cache.py` | Validate records and write the AutoGeo cache and field-level audit |
| `tools/eval_autogeo_ablation.py` | Run the frozen-checkpoint conditions and write metrics and predictions |

## Environment contract

`GEO_FIELDS` has 27 entries in a fixed order:

- coordinates: `longitude`, `latitude`;
- terrain: `elevation`, `slope`, `aspect`;
- soil moisture: `soil_moisture_0_5cm`, `soil_moisture_5_15cm`, `soil_moisture_15_30cm`;
- bioclimatic variables: `bio01` to `bio19`.

A record carries `schema_version: forestllava-autogeo-v1`, its `sample_id`, provider identity, source mapping and the 25 environment fields. Missing values are serialized as `null`. When building a cache, unavailable fields receive value `0.0` with validity mask `False`; they are never imputed. Evaluation conditions can therefore distinguish observed values from missing ones.

| Provider | Fields available | Sources and notes |
|---|---|---|
| `coordinate_only` | 2/27: longitude, latitude | GeoTIFF metadata only; all 25 environment fields are missing. |
| `local_raster` | 24/27 in the supplied offline profile: coordinates, elevation, slope, aspect and `bio01`–`bio19` | Center sampled with rasterio from WorldClim 2.1 2.5-minute rasters; aspect/slope derived from the elevation raster. The three soil-moisture fields are absent and masked. |
| `gee` | 27/27 when all collections are available | Earth Engine queries at the native source scales: SRTM terrain at 30 m, SoilGrids at 250 m and WorldClim BIO at 927.67 m. Requires `earthengine-api`, authentication and optionally an Earth Engine project. |

The Earth Engine provider is an online fallback for the full 25-field environment. Its values are fetched at run time; unlike the archived benchmark records, they are not a frozen bundle, so upstream collection updates can change them. The public archive does not include the stored benchmark environment records.

## Configuration templates

Three editable templates are provided under `configs/autogeo/`:

| Config | Provider / condition | Output directory (relative to repository root) |
|---|---|---|
| `us50_autogeo_local.yaml` | `local_raster`, `autogeo_local` | `outputs/experiments/autogeo/us50/evaluation_autogeo_local` |
| `us50_coordinate_only.yaml` | `coordinate_only`, `coordinate_only` | `outputs/experiments/autogeo/us50/evaluation_coordinate_only` |
| `us50_frozen_ablation.yaml` | `gee`, `autogeo` | `outputs/experiments/autogeo/us50/evaluation` |

The template paths describe the public layout but no data, rasters or weights are bundled. Copy, mount or link the required assets and edit the YAML if they live elsewhere:

- `paths.base_cache`: the public US-50 test cache at `artifacts/caches/forestllava_semalign_geo/test.pt` (see [`docs/reproducibility.md`](../../docs/reproducibility.md), Section 3.3), with 4,551 expected samples;
- `paths.optical_dir`, `paths.msi_dir`, `paths.sar_dir`: aligned modality GeoTIFFs; filenames must start with the sample ID followed by `_` (for example `3363136_..._US_SAR.tif`);
- `paths.checkpoint`: released or locally produced `checkpoints/stage3/geo/calibration.pth`;
- `paths.environment_records`, `paths.autogeo_cache`, `paths.centers_manifest`: writable directories/files under `artifacts/` and `outputs/`; local caches and rasters should not be committed.

`protocol.max_center_delta_m` (default 5 m), `strict_sources`, `allow_missing_environment` and `expected_samples` are checked explicitly. `config_fingerprint` is derived from the resolved configuration and written to the audits.

## Offline WorldClim profile (24/27 fields)

WorldClim 2.1 base rasters are distributed by the WorldClim project (`https://www.worldclim.org/data/worldclim21.html`; base archives are served from `https://geodata.ucdavis.edu/climate/worldclim/2_1/base`). From the repository root:

```bash
python -m forestllava.autogeo.tools.prepare_autogeo_worldclim \
  --output artifacts/autogeo/rasters/worldclim_2_1_2.5m \
  --archives-only --require-elevation
```

`--archives-only` never accesses the network: place `wc2.1_2.5m_bio.zip` and `wc2.1_2.5m_elev.zip` in `artifacts/autogeo/rasters/worldclim_2_1_2.5m/downloads/`. Without `--archives-only`, the tool downloads the two archives if needed. The command extracts the 19 BIO rasters, derives `elevation.tif`, `slope.tif` and `aspect.tif`, applies the documented scale factors and writes a preparation audit. BIO-only preparation is possible without `--require-elevation`, but the supplied local configuration expects terrain.

The three soil-moisture fields are intentionally unavailable in this offline profile. Their mask is `False`; they are not filled from a different product. The 24 available fields are still sufficient for the AutoGeo-local fallback evaluated in the paper.

## End-to-end workflow

Run from the repository root. The local template expects the WorldClim rasters above and the base cache, three image directories and Stage-3 checkpoint at the configured paths.

1. Check local raster readiness, then query environment records at sample centers. The query is resumable; already validated records are skipped.

```bash
python -m forestllava.autogeo.tools.query_autogeo_environment \
  --config configs/autogeo/us50_autogeo_local.yaml --preflight

python -m forestllava.autogeo.tools.query_autogeo_environment \
  --config configs/autogeo/us50_autogeo_local.yaml
```

For a partial run, add `--start N --end M` (end exclusive) to the query command. A non-ready preflight exits with status 4 and lists missing rasters. Records and `provider_audit.json` are written under `artifacts/autogeo/us50_test/local_worldclim_json/`.

2. Audit the Optical/MSI/SAR centers against the configured tolerance and write `artifacts/autogeo/us50/cache/test_centers.jsonl` plus `.audit.json`.

```bash
python -m forestllava.autogeo.tools.audit_autogeo_centers \
  --config configs/autogeo/us50_autogeo_local.yaml
```

3. Validate all records and build the AutoGeo test cache. This retains sample IDs, labels, visual features, prototypes and hierarchy from the base cache and replaces only `geo_values`/`geo_mask`; it writes `test_autogeo_local.pt`, its `.audit.json` field comparison and the centers manifest.

```bash
python -m forestllava.autogeo.tools.build_autogeo_cache \
  --config configs/autogeo/us50_autogeo_local.yaml
```

4. Evaluate the frozen checkpoint under the stored-Geo, no-Geo, AutoGeo and perturbed-Geo conditions. The evaluator writes `metrics.json`, `summary.md` and `predictions.pt` to the configured output directory.

```bash
python -m forestllava.autogeo.tools.eval_autogeo_ablation \
  --config configs/autogeo/us50_autogeo_local.yaml
```

The coordinate-only control uses the same four steps with `--config configs/autogeo/us50_coordinate_only.yaml`; no raster preparation is required. For the Earth Engine full-environment route, install and authenticate Earth Engine first (`pip install earthengine-api`; set `provider.project` in the YAML or `EARTHENGINE_PROJECT`), then run the same tools with `--config configs/autogeo/us50_frozen_ablation.yaml`. Its condition is named `autogeo`, and it writes to the `evaluation` output directory rather than the local or coordinate-only directory.

## Outputs and safeguards

- Environment records are validated for sample ID, schema version, provider, source contract and finite numeric values. Source mismatches fail under `strict_sources: true`.
- The cache builder verifies that the base sample count matches `expected_samples` and reports per-field valid counts, agreement statistics and coordinate errors. It refuses missing records when `allow_missing_environment` is `false`.
- `eval_autogeo_ablation.py` checks that caches have identical sample IDs, labels, visual features and prototypes before evaluating. Perturbation and alignment use local RNGs seeded from the configuration (`seed: 42` in the templates).
- The output preserves the stored Geo cache and checkpoint; generated rasters, environment records, caches and metrics stay under `artifacts/` and `outputs/`, which are ignored by Git.

## Optional dependencies

The core and offline workflow use NumPy, PyYAML, Rasterio and PyTorch, already provided by the Stage-3 environment (`requirements/stage3.txt`). Only the `gee` provider needs the optional `earthengine-api` package and Earth Engine credentials. No network access is required for the local profile or for the offline workflow.
