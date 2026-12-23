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
forest_clip/
  data/                   Forest dataset readers and feature utilities
  model/                  Optical, MSI, SAR, fusion, text, and Geo modules
  train/                  Stage 1–3 training entry points and shared training code
  tools/                  Cache and data utilities
forest_llava/
  data/                   Instruction and semantic-cache readers
  eval/                   Language-stage evaluation
  model/                  Connector and Forest-LLaVA model
  train/                  Stage 4 training entry points
third_party/geotreeclip/  GeoTreeCLIP model components used by the pipeline
artifacts/                Local pretrained models and checkpoints
outputs/                  Training logs and experiment outputs
```

Model-specific helper modules are located beside the encoders or trainers that use them. This keeps active dependencies within the corresponding stage packages.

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

Pretrained backbones are expected under `artifacts/pretrained/`. Stage checkpoints and adapters use `artifacts/checkpoints/` and `artifacts/adapters/`; the released mainline weights can be obtained from [minute1028/forestllava-codeweights](https://huggingface.co/minute1028/forestllava-codeweights) and copied under `artifacts/` with the layout in [`docs/weights-release.md`](docs/weights-release.md). Exported Stage-3 semantic features and Geo caches use `artifacts/exports/` and `artifacts/caches/`. Logs and other run outputs go under `outputs/`. These folders are excluded from Git. See [`docs/pretrained-assets.md`](docs/pretrained-assets.md) for the full asset list and expected paths, [`artifacts/README.md`](artifacts/README.md) for the local layout, and [`docs/reproducibility.md`](docs/reproducibility.md) for the complete four-stage command sequence and cache generation.

## Training entry points

Run each module from the repository root. Stage 3 trains the single-modal semantic projections before fused semantic alignment and Geo calibration. Use `--help` to view the options for a stage.

```bash
# Stage 1: modality-specific encoders
python -m forest_clip.train.optical.train_optical_adapter_v7 --help
python -m forest_clip.train.msi.train_msi_spectral_v7 --help
python -m forest_clip.train.sar.train_sar_v7 --help

# Stage 2: ForestFusion classification
python -m forest_clip.train.visual_fusion.train_visual_fusion_v9d_cls --help

# Stage 3: semantic alignment and Geo calibration
python -m forest_clip.train.semclip.train_single_modal_semclip --help
python -m forest_clip.train.visual_fusion.train_visual_fusion_v9d_clip \
  --config configs/stage3/forestfusion_semalign.yaml --help
python -m forest_clip.train.geo.train_semalign_geo_fusion --help

# Stage 4: connector warm-up followed by instruction LoRA
python -m forest_llava.train.train_connector_warmup --help
python -m forest_llava.train.train_instruction_lora --help

# Dataset caches, semantic evidence caches, and evaluation
python -m forest_clip.tools.build_semalign_geo_cache --help
python -m forest_llava.tools.build_semantic_cache --help
python -m forest_llava.eval.generate_predictions --help
python -m forest_llava.eval.eval_forestllava --help
```

Stage 4 requires instruction data, Stage-3 Geo caches, and semantic evidence caches produced by the earlier stages (`forest_clip.tools.build_semalign_geo_cache` and `forest_llava.tools.build_semantic_cache`). The configuration file is `configs/stage4/forestllava_rsllava_7b.yaml`. Complete stage-by-stage commands, expected intermediate files, Stage-3 semantic export and cache generation, and Stage-4 instruction setup are provided in [`docs/reproducibility.md`](docs/reproducibility.md).

## Dataset reader and GeoTreeCLIP components

The single-sample reader is maintained in `forest_clip/data/forest_tif_dataset.py`. The aligned multimodal loader used by ForestFusion training is `ForestFusionDataset` in `forest_clip/data/forest_fusion_dataset.py`. GeoTreeCLIP model components are kept in `third_party/geotreeclip/` to make that dependency explicit.

## License

Forest-LLaVA code maintained in this repository is released under the MIT License. Third-party components and pretrained or trained model weights are outside this license and follow their applicable terms. See [`LICENSE`](LICENSE) and [`docs/licensing.md`](docs/licensing.md).
