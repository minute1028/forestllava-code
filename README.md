# Forest-LLaVA training code

中文版：[README.zh-CN.md](README.zh-CN.md)

This repository contains the code for the four-stage Forest-LLaVA pipeline. Stage 1 trains the Optical, MSI, and SAR encoders. Stage 2 trains ForestFusion. Stage 3 performs semantic alignment and geographic calibration. Stage 4 trains the language connector and instruction-tuned language model.

Code, dataset, and trained weights are distributed separately. The dataset is available at the GitHub repository [ForestLLaVA dataset](https://github.com/minute1028/forestllava-dataset) and the Hugging Face Dataset repository [minute1028/forestllava-dataset](https://huggingface.co/datasets/minute1028/forestllava-dataset). The released US-50 checkpoints and LoRA adapter are in the Hugging Face model repository [Forest-LLaVA model weights](https://huggingface.co/minute1028/forestllava-codeweights). Model files are not stored in this Git repository.

## Repository layout

```text
configs/
  stage2/                 ForestFusion classification configuration
  stage3/                 Semantic alignment and Geo calibration configurations
  stage4/                 Language-model configuration
forestllava/
  common/                 Shared datasets, losses, and model building blocks
  stage1_single_modal/    Optical, MSI, and SAR encoders and training code
  stage2_fusion/          ForestFusion models and classification training
  stage3_semalign_geo/    SemAlign, Geo calibration, and semantic/Geo cache tools
  stage4_language/        Connector, instruction LoRA, generation, and evaluation
third_party/geotreeclip/  GeoTreeCLIP model components used by the pipeline
artifacts/                Local upstream pretrained models and adapters
checkpoints/              Released project weights, downloaded from Hugging Face
outputs/                  Training checkpoints, logs, and experiment outputs
```

Model-specific helper modules are located beside the encoders or trainers that use them. This keeps active dependencies within the corresponding stage packages.

The public package contains the maintained four-stage pipeline only. Legacy standalone OCMRF models, the score-guided/score-evidence trainer, and their compatibility modules are not shipped. The supported Stage-2 entry point is `forestllava.stage2_fusion.training.train_classification`; Stage 3 supplies its aligned fusion core through `forestllava.stage3_semalign_geo.semalign.train_fused`. Removed legacy helper paths raise an actionable error instead of silently loading an older training route. This cleanup was completed on 2026-12-27 (Asia/Shanghai); the pre-cleanup snapshots are retained outside Git on the authors' server and are not part of the public distribution.

## Installation

The provided Conda specification creates the development environment used for this codebase. It specifies Python 3.10, PyTorch 2.8.0 with CUDA 12.8 wheels, TorchVision 0.23.0 with CUDA 12.8 wheels, and the dependencies for all four stages. Run the command from the repository root.

```bash
conda env create -f environment.yml
conda activate forestllava
```

For a different operating system, CUDA version, or CPU-only setup, create your own Python environment and install a matching PyTorch build first. Then install the stage requirements. Stage 2 builds on Stage 1, and Stage 3 builds on Stage 2.

```bash
pip install -r requirements/stage1.txt
pip install -r requirements/stage2.txt
pip install -r requirements/stage3.txt
pip install -r requirements/stage4.txt
```

Use `pip install -r requirements/all.txt` to install dependencies for all stages. To install the checkout as an editable package, use `pip install -e '.[stage1]'`, `pip install -e '.[stage2]'`, `pip install -e '.[stage3]'`, `pip install -e '.[stage4]'`, or `pip install -e '.[all]'`. The same stage groups are defined in `pyproject.toml`. See [`docs/dependencies.md`](docs/dependencies.md) for the environment specification and version ranges.
Run the import and configuration smoke tests with `python -m unittest discover -s tests -v`.

## Data and model assets

Training data and model files are kept outside Git. Run commands from the repository root. The default dataset location is `data/forestllava_dataset/`. The expected dataset folders include `验证子数据集/`, `遥感影像/光学/`, `遥感影像/多光谱/`, `遥感影像/SAR/`, and `标签/`. If the dataset is elsewhere, pass the corresponding path arguments or update the YAML configuration. The split files and instructions are maintained in the [GitHub dataset repository](https://github.com/minute1028/forestllava-dataset), and the processed imagery and annotation archives are available from the [Hugging Face Dataset repository](https://huggingface.co/datasets/minute1028/forestllava-dataset).

Upstream pretrained backbones and initialization adapters are expected under `artifacts/pretrained/` and `artifacts/adapters/`. The released project weights are distributed separately by [minute1028/forestllava-codeweights](https://huggingface.co/minute1028/forestllava-codeweights) under a stage-oriented `checkpoints/` layout. Clone that repository separately and move its `checkpoints/` directory to this code repository's root; the released checkpoint paths then match the configuration defaults. Newly trained checkpoints are written under `outputs/checkpoints/`. Exported Stage-3 semantic features and Geo caches use `artifacts/exports/` and `artifacts/caches/`. Logs and other run outputs go under `outputs/`. These folders are excluded from Git. See [`docs/weights-release.md`](docs/weights-release.md), [`docs/pretrained-assets.md`](docs/pretrained-assets.md), [`artifacts/README.md`](artifacts/README.md), and [`docs/reproducibility.md`](docs/reproducibility.md).

## Training entry points

Run each module from the repository root. Stage 3 trains the single-modal semantic projections before fused semantic alignment and Geo calibration. Use `--help` to view the options for a stage.

```bash
# Stage 1: modality-specific encoders
python -m forestllava.stage1_single_modal.training.optical.train --help
python -m forestllava.stage1_single_modal.training.msi.train --help
python -m forestllava.stage1_single_modal.training.sar.train --help

# Stage 2: ForestFusion classification
python -m forestllava.stage2_fusion.training.train_classification --help

# Stage 3: semantic alignment and Geo calibration
python -m forestllava.stage3_semalign_geo.semalign.train_single_modal --help
python -m forestllava.stage3_semalign_geo.semalign.train_fused \
  --config configs/stage3/forestfusion_semalign.yaml --help
python -m forestllava.stage3_semalign_geo.geo.train --help

# Stage 4: connector warm-up followed by instruction LoRA
python -m forestllava.stage4_language.training.train_connector_warmup --help
python -m forestllava.stage4_language.training.train_instruction_lora --help

# Dataset caches, semantic evidence caches, and evaluation
python -m forestllava.stage3_semalign_geo.tools.build_semantic_geo_cache --help
python -m forestllava.stage4_language.tools.build_semantic_cache --help
python -m forestllava.stage4_language.evaluation.generate_predictions --help
python -m forestllava.stage4_language.evaluation.eval_forestllava --help
```

Stage 4 requires instruction data, Stage-3 Geo caches, and semantic evidence caches produced by the earlier stages (`forestllava.stage3_semalign_geo.tools.build_semantic_geo_cache` and `forestllava.stage4_language.tools.build_semantic_cache`). The configuration file is `configs/stage4/forestllava_rsllava_7b.yaml`. Complete stage-by-stage commands, expected intermediate files, Stage-3 semantic export and cache generation, and Stage-4 instruction setup are provided in [`docs/reproducibility.md`](docs/reproducibility.md).

## Dataset reader and GeoTreeCLIP components

The single-sample reader is maintained in `forestllava/common/data/forest_tif_dataset.py`. The aligned multimodal loader used by ForestFusion training is `ForestFusionDataset` in `forestllava/common/data/forest_fusion_dataset.py`. GeoTreeCLIP model components are kept in `third_party/geotreeclip/` to make that dependency explicit.

## License

Forest-LLaVA code maintained in this repository is released under the MIT License. Third-party components and pretrained or trained model weights are outside this license and follow their applicable terms. See [`LICENSE`](LICENSE) and [`docs/licensing.md`](docs/licensing.md).
