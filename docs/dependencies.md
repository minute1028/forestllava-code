# Dependencies and local assets

## Supported software versions

The provided `environment.yml` creates a Conda environment named `forestllava` with Python 3.10, PyTorch 2.8.0, TorchVision 0.23.0, and CUDA 12.8 PyTorch wheels, followed by the dependencies for all four stages. Create it from the repository root with:

```bash
conda env create -f environment.yml
conda activate forestllava
```

The equivalent key environment settings are listed below for users who prefer to create their own environment.

| Setting | Value |
|---|---|
| Conda environment name | `forestllava` |
| Python | `3.10` |
| Conda channels | `pytorch`, `nvidia`, `conda-forge`, `defaults` |
| PyTorch | `2.8.0+cu128` |
| TorchVision | `0.23.0+cu128` |
| PyTorch wheel index | `https://download.pytorch.org/whl/cu128` |
| Additional Python build tools | `pip`, `setuptools>=64`, `wheel` |

For a different operating system, CUDA version, or CPU-only setup, create a compatible Python environment and install a matching PyTorch build. Python 3.10–3.12 is supported by the package metadata. CUDA is only needed for GPU execution.

## Python packages

`pyproject.toml` defines optional installation groups by training stage. Matching requirement files are provided in `requirements/` for direct installation.

| Stage | Main packages |
|---|---|
| Shared | NumPy, PyYAML, tqdm |
| Stage 1 | Rasterio, PyTorch, TorchVision, OpenCLIP, timm, PEFT, Transformers |
| Stage 2 | Stage 1 dependencies, reused by the ForestFusion trainer |
| Stage 3 | Stage 2 packages, Safetensors, SentencePiece |
| Stage 4 | PyTorch, TorchVision, Transformers, Accelerate, PEFT, SentencePiece, Safetensors |

Key version constraints are maintained in both `pyproject.toml` and the matching `requirements/*.txt` files.

| Package | Version requirement |
|---|---|
| Python | 3.10–3.12 |
| NumPy | `>=1.26,<3` |
| PyYAML | `>=6.0` |
| PyTorch | `>=2.8` |
| TorchVision | `>=0.23` |
| OpenCLIP | `>=2.24` |
| timm | `>=1.0` |
| PEFT | `>=0.19,<0.20` |
| Transformers | `>=4.57,<5` |
| tokenizers | `>=0.22,<0.23` |
| Accelerate | `>=1.13,<2` |
| Safetensors | `>=0.4` |
| SentencePiece | `>=0.2` |

Install a single stage with `pip install -r requirements/stage1.txt` through `pip install -r requirements/stage4.txt`, or use the corresponding editable install extra such as `pip install -e '.[stage1]'`. Install all stages with `pip install -r requirements/all.txt` or `pip install -e '.[all]'`. Since PyTorch wheels depend on the operating system and CUDA version, select the appropriate build before installing these requirements.

### AutoGeo optional dependencies

The AutoGeo-local environment fallback and its CPU tests use NumPy, PyYAML, Rasterio and PyTorch, which are included in the Stage-3 environment (`requirements/stage3.txt`). The optional `gee` provider is the only component requiring an additional package: install `earthengine-api` and configure Earth Engine authentication before using `configs/autogeo/us50_frozen_ablation.yaml`. It is not required for the offline WorldClim profile. See [`forestllava/autogeo/README.md`](../forestllava/autogeo/README.md) for the environment contract and workflow.

## Data and pretrained files

Dataset and pretrained model files are not included. Default data paths are relative to the repository root and point into `data/forestllava_dataset/`. The YAML files in `configs/` contain the default paths used by the later stages. See [`pretrained-assets.md`](pretrained-assets.md) for the complete asset list, expected paths, upstream sources, and licensing notes, and [`reproducibility.md`](reproducibility.md) for the four-stage command sequence and Geo cache generation.

Upstream pretrained files use paths under `artifacts/pretrained/`. The defaults include the RemoteCLIP, DINOv3, DeCUR, GGTClip, and CLIP assets referenced by the modality encoders. Initialization adapters from upstream projects use `artifacts/adapters/`. Released Forest-LLaVA checkpoints use `checkpoints/`; new training checkpoints use `outputs/checkpoints/`, and experiment output uses `outputs/experiments/`. Replace these paths in the configuration files or provide path arguments when assets are stored elsewhere.

## Bundled model component

The GeoTreeCLIP model module used by the pipeline is located in `third_party/geotreeclip/models.py`. The project-specific TIFF dataset reader is `forestllava/common/data/forest_tif_dataset.py`. Both are imported as packages by the training entry points.
